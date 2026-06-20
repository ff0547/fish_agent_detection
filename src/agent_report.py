def generate_agent_report(detections, original_quality, enhanced_quality):
    target_count = len(detections)

    if target_count == 0:
        return (
            "当前图像中未检测到明显目标。\n\n"
            "可能原因包括：目标过小、雾化严重、目标与背景颜色接近、局部遮挡或光照不足。"
            "建议降低置信度阈值到 0.15 左右，或开启切片检测以提高小目标召回率。"
        )

    confidences = [item["confidence"] for item in detections]

    avg_conf = sum(confidences) / len(confidences)
    max_conf = max(confidences)
    min_conf = min(confidences)

    brightness_change = enhanced_quality["brightness"] - original_quality["brightness"]
    contrast_change = enhanced_quality["contrast"] - original_quality["contrast"]

    if avg_conf >= 0.8:
        reliability = "模型检测结果较稳定，整体置信度较高。"
    elif avg_conf >= 0.5:
        reliability = "模型检测结果基本可信，但低质量区域仍可能存在漏检或误检。"
    else:
        reliability = "模型检测结果置信度偏低，建议结合图像内容人工复核。"

    if contrast_change > 0:
        enhance_text = "增强后图像对比度提升，目标边缘和局部纹理更清晰。"
    else:
        enhance_text = "增强后整体对比度提升不明显，可能需要启用切片检测或进一步调整阈值。"

    if brightness_change > 0:
        brightness_text = "增强处理提高了图像整体亮度，有利于暗部目标检出。"
    elif brightness_change < 0:
        brightness_text = "增强处理降低了整体亮度，但可能增强了局部细节和边缘。"
    else:
        brightness_text = "增强前后亮度变化较小。"

    return f"""
当前图像共检测到 {target_count} 个目标。

一、检测结果统计
- 平均置信度：{avg_conf:.2f}
- 最高置信度：{max_conf:.2f}
- 最低置信度：{min_conf:.2f}

二、图像质量变化
- 原图亮度：{original_quality['brightness']:.2f}
- 增强图亮度：{enhanced_quality['brightness']:.2f}
- 亮度变化：{brightness_change:.2f}
- 原图对比度：{original_quality['contrast']:.2f}
- 增强图对比度：{enhanced_quality['contrast']:.2f}
- 对比度变化：{contrast_change:.2f}

三、Agent 分析结论
{reliability}
{brightness_text}
{enhance_text}
对于遮挡、模糊、颜色接近背景或尺寸很小的目标，建议使用较低阈值并开启切片检测。
"""
