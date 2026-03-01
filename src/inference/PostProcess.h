#pragma once
/**
 * PostProcess.h - YOLOv11 后处理模块
 * 
 * Stage 4: NPU 推理链路
 * 
 * 功能:
 *   1. 解析 RKNN INT8 量化输出
 *   2. 支持 YOLOv11 双输出格式: [1,4,8400] boxes + [1,80,8400] scores
 *   3. 置信度过滤 + NMS (非极大值抑制)
 *   4. 坐标映射回原始分辨率
 */

#include <vector>
#include <string>
#include <cstdint>

#include "core/VideoTypes.h"
#include "rknn_api.h"

using namespace std;

/**
 * PostProcessor - YOLO 后处理器
 */
class PostProcessor
{
public:
    /**
     * 构造函数
     * @param confThreshold  置信度阈值 (默认 0.25)
     * @param nmsThreshold   NMS IoU 阈值 (默认 0.45)
     * @param numClasses     目标类别数量 (默认 80, COCO)
     */
    PostProcessor(float confThreshold = 0.25f,
                  float nmsThreshold = 0.45f,
                  int numClasses = 80);

    /**
     * 处理 YOLOv11 的推理输出，返回检测结果
     * 
     * @param outputs     RKNN 输出数组
     * @param outputAttrs 输出 Tensor 属性数组
     * @param numOutputs  输出 Tensor 数量
     * @param modelWidth  模型输入宽度 (如 640)
     * @param modelHeight 模型输入高度 (如 640)
     * @param origWidth   原始图像宽度 (如 1920)
     * @param origHeight  原始图像高度 (如 1080)
     * @return 检测到的目标列表
     */
    vector<ObjectBox> process(const rknn_output* outputs,
                              const rknn_tensor_attr* outputAttrs,
                              int numOutputs,
                              int modelWidth, int modelHeight,
                              int origWidth, int origHeight);

    /**
     * 加载 COCO 类别名称
     */
    void loadClassNames(const vector<string>& names);

    /**
     * 获取类别名称
     */
    const string& getClassName(int classId) const;

private:
    /**
     * YOLOv11 双输出解析
     * 输出0 = [1,4,8400] boxes (INT8)
     * 输出1 = [1,80,8400] scores (INT8)
     */
    void parseYolo11TwoOutput(const rknn_output* outputs,
                               const rknn_tensor_attr* outputAttrs,
                               int modelWidth, int modelHeight,
                               vector<float>& boxes,
                               vector<float>& scores,
                               vector<int>& classIds);

    /**
     * 执行 NMS
     */
    void nms(vector<float>& boxes,
             vector<float>& scores,
             vector<int>& classIds,
             vector<int>& keepIndices);

    /**
     * 计算两个矩形框的 IoU
     */
    static float calculateIoU(float x1, float y1, float w1, float h1,
                                float x2, float y2, float w2, float h2);

    /**
     * 按置信度降序排序
     */
    static void sortByScore(vector<float>& scores, vector<int>& indices);

private:
    float m_confThreshold;
    float m_nmsThreshold;
    int m_numClasses;

    vector<string> m_classNames;

    // 默认 COCO 80 类名称
    static const vector<string> COCO_NAMES;
};
