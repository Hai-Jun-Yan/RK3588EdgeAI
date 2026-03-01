#pragma once
/**
 * ThreadSafeQueue.h - 线程安全队列模板
 * 
 * 生产者-消费者模型的核心组件
 * 支持最大容量限制，当队列满时会自动丢弃最旧的帧，防止内存无限增长
 */

#include <queue>
#include <mutex>
#include <condition_variable>
#include <cstddef>

// 引入标准命名空间，方便新手直接使用 queue, mutex 等
using namespace std;

/**
 * ThreadSafeQueue 模板类实现了一个线程安全的阻塞队列
 */
template<typename T>
class ThreadSafeQueue
{
public:
    /**
     * 构造函数
     */
    ThreadSafeQueue() = default;

    /**
     * 析构函数
     */
    ~ThreadSafeQueue() = default;

    // 禁止对象拷贝和赋值
    ThreadSafeQueue(const ThreadSafeQueue&) = delete;
    ThreadSafeQueue& operator=(const ThreadSafeQueue&) = delete;

    /**
     * 生产者调用：将数据存入队列 (非阻塞)
     * 如果队列已达到最大容量，则先弹出最旧的数据，再存入新数据
     * @param item 要存入的数据项
     */
    void push(const T& item)
    {
        lock_guard<mutex> lock(m_mutex);
        
        // 如果队列超过最大长度，循环弹出最前面的(最旧的)数据
        while (m_queue.size() >= m_max_size)
        {
            m_queue.pop();
        }
        
        m_queue.push(item);
        
        // 唤醒一个正在等待数据的消费者线程
        m_cond.notify_one();
    }

    /**
     * 消费者调用：尝试从队列中取出一个数据 (非阻塞)
     * @param item 用于存放取出的数据的变量引用
     * @return 如果成功取出数据返回 true，如果队列为空返回 false
     */
    bool try_pop(T& item)
    {
        lock_guard<mutex> lock(m_mutex);
        
        if (m_queue.empty())
        {
            return false;
        }
        
        item = m_queue.front();
        m_queue.pop();
        return true;
    }

    /**
     * 消费者调用：阻塞等待直到有数据可取或队列被停止
     * @return 取出的数据项，如果队列已停止且为空则返回默认构造的 T
     */
    T wait_and_pop()
    {
        unique_lock<mutex> lock(m_mutex);
        
        // 等待条件：队列不为空 或者 队列已经收到停止信号
        m_cond.wait(lock, [this] { return !m_queue.empty() || m_stopped; });
        
        if (m_stopped && m_queue.empty())
        {
            return T{};
        }
        
        T item = m_queue.front();
        m_queue.pop();
        return item;
    }

    /**
     * 清空队列中的所有数据
     */
    void clear()
    {
        lock_guard<mutex> lock(m_mutex);
        queue<T> empty;
        swap(m_queue, empty);
    }

    /**
     * 获取当前队列中存储的数据个数
     * @return 队列深度
     */
    size_t size() const
    {
        lock_guard<mutex> lock(m_mutex);
        return m_queue.size();
    }

    /**
     * 设置队列的最大容量限制
     * @param n 最大容量数值
     */
    void set_max_size(size_t n)
    {
        lock_guard<mutex> lock(m_mutex);
        m_max_size = n;
    }

    /**
     * 停止队列运行，并唤醒所有阻塞在 wait_and_pop 的线程
     */
    void stop()
    {
        lock_guard<mutex> lock(m_mutex);
        m_stopped = true;
        m_cond.notify_all();
    }

    /**
     * 重置队列状态，使其可以重新开始使用
     */
    void reset()
    {
        lock_guard<mutex> lock(m_mutex);
        m_stopped = false;
    }

    /**
     * 检查队列是否已停止
     * @return 已停止返回 true
     */
    bool is_stopped() const
    {
        lock_guard<mutex> lock(m_mutex);
        return m_stopped;
    }

private:
    queue<T> m_queue;               // 内部使用的标准库队列
    mutable mutex m_mutex;               // 互斥锁，保证线程安全
    condition_variable m_cond;      // 条件变量，用于线程间的同步等待
    size_t m_max_size = 30;              // 默认最大缓存 30 帧 (约 1 秒的视频)
    bool m_stopped = false;              // 队列是否处于停止状态的标志
};

