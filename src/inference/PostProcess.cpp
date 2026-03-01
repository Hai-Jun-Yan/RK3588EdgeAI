/**
 * PostProcess.cpp - YOLOv11 后处理实现
 * 
 * Stage 4: NPU 推理链路
 * 
 * 参考自 postprocess.cpp，适配到本项目的数据结构 (ObjectBox)
 * 
 * 核心流程:
 *   1. NCHW → NHWC 数据重排 (缓存友好)
 *   2. INT8 量化域阈值过滤 (避免不必要的浮点转换)
 *   3. NMS 非极大值抑制
 *   4. 坐标映射回原始分辨率
 */

#include "inference/PostProcess.h"

#include <cmath>
#include <cstring>
#include <algorithm>
#include <set>
#include <iostream>
#include <numeric>

using namespace std;

// ============================================================
// COCO 80 类名称
// ============================================================

const vector<string> PostProcessor::COCO_NAMES = {
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck",
    "boat", "traffic light", "fire hydrant", "stop sign", "parking meter", "bench",
    "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra",
    "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove",
    "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup",
    "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear",
    "hair drier", "toothbrush"
};

// ============================================================
// 构造函数
// ============================================================

PostProcessor::PostProcessor(float confThreshold, float nmsThreshold, int numClasses)
    : m_confThreshold(confThreshold)
    , m_nmsThreshold(nmsThreshold)
    , m_numClasses(numClasses)
    , m_classNames(COCO_NAMES)
{
}

// ============================================================
// 类别名称管理
// ============================================================

void PostProcessor::loadClassNames(const vector<string>& names)
{
    m_classNames = names;
}

const string& PostProcessor::getClassName(int classId) const
{
    static const string unknown = "unknown";
    if (classId >= 0 && classId < static_cast<int>(m_classNames.size()))
    {
        return m_classNames[classId];
    }
    return unknown;
}

// ============================================================
// 主处理函数
// ============================================================

vector<ObjectBox> PostProcessor::process(const rknn_output* outputs,
                                          const rknn_tensor_attr* outputAttrs,
                                          int numOutputs,
                                          int modelWidth, int modelHeight,
                                          int origWidth, int origHeight)
{
    vector<ObjectBox> results;

    if (!outputs || !outputAttrs || numOutputs < 1)
    {
        return results;
    }

    // 1. 解析模型输出
    vector<float> boxes;
    vector<float> scores;
    vector<int> classIds;

    // 判断 YOLOv11 双输出格式: 输出0=[1,4,8400], 输出1=[1,80,8400]
    bool isYolo11TwoOut = (numOutputs == 2 &&
                           outputAttrs[0].n_dims == 3 &&
                           outputAttrs[1].n_dims == 3 &&
                           outputAttrs[0].dims[1] == 4 &&
                           outputAttrs[1].dims[1] == static_cast<uint32_t>(m_numClasses));

    if (isYolo11TwoOut)
    {
        parseYolo11TwoOutput(outputs, outputAttrs, modelWidth, modelHeight,
                              boxes, scores, classIds);
    }
    else
    {
        cerr << "[PostProcess] 不支持的输出格式 (numOutputs=" << numOutputs << ")" << endl;
        return results;
    }

    if (scores.empty())
    {
        return results;
    }

    // 2. NMS
    vector<int> keepIndices;
    nms(boxes, scores, classIds, keepIndices);

    // 3. 坐标映射回原始分辨率
    float scaleX = static_cast<float>(origWidth) / static_cast<float>(modelWidth);
    float scaleY = static_cast<float>(origHeight) / static_cast<float>(modelHeight);

    for (int idx : keepIndices)
    {
        ObjectBox obj;

        float x = boxes[idx * 4 + 0] * scaleX;
        float y = boxes[idx * 4 + 1] * scaleY;
        float w = boxes[idx * 4 + 2] * scaleX;
        float h = boxes[idx * 4 + 3] * scaleY;

        // 裁剪到图像边界
        obj.x = max(0, min(static_cast<int>(x), origWidth - 1));
        obj.y = max(0, min(static_cast<int>(y), origHeight - 1));
        obj.w = max(1, min(static_cast<int>(w), origWidth - obj.x));
        obj.h = max(1, min(static_cast<int>(h), origHeight - obj.y));

        obj.class_id = classIds[idx];
        obj.confidence = scores[idx];
        obj.label = getClassName(obj.class_id);

        results.push_back(obj);
    }

    return results;
}

// ============================================================
// YOLOv11 双输出解析
// ============================================================

void PostProcessor::parseYolo11TwoOutput(const rknn_output* outputs,
                                          const rknn_tensor_attr* outputAttrs,
                                          int modelWidth, int modelHeight,
                                          vector<float>& boxes,
                                          vector<float>& scores,
                                          vector<int>& classIds)
{
    (void)modelWidth;
    (void)modelHeight;

    const int numAnchors = outputAttrs[0].dims[2];  // 8400

    // 获取量化参数
    int32_t boxZp = outputAttrs[0].zp;
    float boxScale = outputAttrs[0].scale;
    int32_t scoreZp = outputAttrs[1].zp;
    float scoreScale = outputAttrs[1].scale;

    // 将置信度阈值量化到 INT8 域，避免对每个 anchor 做浮点转换
    int8_t scoreThI8 = static_cast<int8_t>(
        max(-128.0f, min(127.0f, roundf(m_confThreshold / scoreScale + scoreZp))));

    // 预分配
    boxes.reserve(300 * 4);
    scores.reserve(300);
    classIds.reserve(300);

    // --- NCHW → NHWC 数据重排 (缓存友好) ---
    const int8_t* boxNCHW = reinterpret_cast<const int8_t*>(outputs[0].buf);
    const int8_t* scoreNCHW = reinterpret_cast<const int8_t*>(outputs[1].buf);

    // 转置 boxes: [1,4,8400] → [8400,4]
    vector<int8_t> boxNHWC(4 * numAnchors);
    for (int c = 0; c < 4; ++c)
    {
        for (int i = 0; i < numAnchors; ++i)
        {
            boxNHWC[i * 4 + c] = boxNCHW[c * numAnchors + i];
        }
    }

    // 转置 scores: [1,80,8400] → [8400,80]
    vector<int8_t> scoreNHWC(m_numClasses * numAnchors);
    for (int c = 0; c < m_numClasses; ++c)
    {
        for (int i = 0; i < numAnchors; ++i)
        {
            scoreNHWC[i * m_numClasses + c] = scoreNCHW[c * numAnchors + i];
        }
    }

    // --- 遍历每个 anchor，筛选高置信度目标 ---
    for (int i = 0; i < numAnchors; ++i)
    {
        const int8_t* scoresPtr = &scoreNHWC[i * m_numClasses];

        // 找最大类别分数 (INT8 域比较)
        int8_t maxScoreQ = -128;
        int maxCls = -1;

        for (int c = 0; c < m_numClasses; ++c)
        {
            if (scoresPtr[c] > maxScoreQ)
            {
                maxScoreQ = scoresPtr[c];
                maxCls = c;
            }
        }

        // 量化域阈值过滤
        if (maxScoreQ < scoreThI8)
        {
            continue;
        }

        // 反量化 box 坐标 (cx, cy, w, h)
        const int8_t* boxPtr = &boxNHWC[i * 4];
        float cx = (boxPtr[0] - boxZp) * boxScale;
        float cy = (boxPtr[1] - boxZp) * boxScale;
        float w  = (boxPtr[2] - boxZp) * boxScale;
        float h  = (boxPtr[3] - boxZp) * boxScale;

        // 转换为 (x1, y1, w, h)
        float x1 = cx - w * 0.5f;
        float y1 = cy - h * 0.5f;

        boxes.push_back(x1);
        boxes.push_back(y1);
        boxes.push_back(w);
        boxes.push_back(h);

        // 反量化分数
        float scoreF = (maxScoreQ - scoreZp) * scoreScale;
        scores.push_back(scoreF);
        classIds.push_back(maxCls);
    }

    // TopK 截断，减少 NMS 负载
    const int maxKeep = 200;
    if (static_cast<int>(scores.size()) > maxKeep)
    {
        vector<int> idx(scores.size());
        iota(idx.begin(), idx.end(), 0);

        nth_element(idx.begin(), idx.begin() + maxKeep, idx.end(),
                    [&](int a, int b) { return scores[a] > scores[b]; });
        idx.resize(maxKeep);

        vector<float> newBoxes;
        vector<float> newScores;
        vector<int> newClassIds;
        newBoxes.reserve(maxKeep * 4);
        newScores.reserve(maxKeep);
        newClassIds.reserve(maxKeep);

        for (int k : idx)
        {
            newBoxes.push_back(boxes[k * 4 + 0]);
            newBoxes.push_back(boxes[k * 4 + 1]);
            newBoxes.push_back(boxes[k * 4 + 2]);
            newBoxes.push_back(boxes[k * 4 + 3]);
            newScores.push_back(scores[k]);
            newClassIds.push_back(classIds[k]);
        }

        boxes.swap(newBoxes);
        scores.swap(newScores);
        classIds.swap(newClassIds);
    }
}

// ============================================================
// NMS (非极大值抑制)
// ============================================================

void PostProcessor::nms(vector<float>& boxes,
                         vector<float>& scores,
                         vector<int>& classIds,
                         vector<int>& keepIndices)
{
    int count = static_cast<int>(scores.size());
    if (count == 0)
    {
        return;
    }

    // 按置信度降序排序
    vector<int> order(count);
    iota(order.begin(), order.end(), 0);
    sortByScore(scores, order);

    // 按类别分组执行 NMS
    set<int> uniqueClasses(classIds.begin(), classIds.end());

    for (int cls : uniqueClasses)
    {
        for (int i = 0; i < count; ++i)
        {
            int n = order[i];
            if (n == -1 || classIds[n] != cls)
            {
                continue;
            }

            for (int j = i + 1; j < count; ++j)
            {
                int m = order[j];
                if (m == -1 || classIds[m] != cls)
                {
                    continue;
                }

                float iou = calculateIoU(
                    boxes[n * 4 + 0], boxes[n * 4 + 1], boxes[n * 4 + 2], boxes[n * 4 + 3],
                    boxes[m * 4 + 0], boxes[m * 4 + 1], boxes[m * 4 + 2], boxes[m * 4 + 3]);

                if (iou > m_nmsThreshold)
                {
                    order[j] = -1;  // 抑制
                }
            }
        }
    }

    // 收集保留的索引
    for (int i = 0; i < count; ++i)
    {
        if (order[i] != -1)
        {
            keepIndices.push_back(order[i]);
        }
    }
}

// ============================================================
// 工具函数
// ============================================================

float PostProcessor::calculateIoU(float x1, float y1, float w1, float h1,
                                    float x2, float y2, float w2, float h2)
{
    float xmin0 = x1, ymin0 = y1, xmax0 = x1 + w1, ymax0 = y1 + h1;
    float xmin1 = x2, ymin1 = y2, xmax1 = x2 + w2, ymax1 = y2 + h2;

    float interW = fmax(0.f, fmin(xmax0, xmax1) - fmax(xmin0, xmin1));
    float interH = fmax(0.f, fmin(ymax0, ymax1) - fmax(ymin0, ymin1));
    float inter = interW * interH;

    float area0 = w1 * h1;
    float area1 = w2 * h2;
    float unionArea = area0 + area1 - inter;

    return unionArea <= 0.f ? 0.f : (inter / unionArea);
}

void PostProcessor::sortByScore(vector<float>& scores, vector<int>& indices)
{
    // 基于 QuickSort 的降序排列 (与 postprocess.cpp 中逻辑一致)
    int count = static_cast<int>(scores.size());
    if (count <= 1)
    {
        return;
    }

    // 使用标准库排序 (足够快，< 2ms for 8400 elements)
    sort(indices.begin(), indices.end(),
         [&scores](int a, int b) { return scores[a] > scores[b]; });
}
