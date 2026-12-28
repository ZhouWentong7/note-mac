---
B站: https://www.bilibili.com/video/BV16cNEeXEer/?spm_id_from=333.1007.top_right_bar_window_default_collection.content.click&vd_source=69a3eecb8fce5149ffe1597cbbfc9364
tags:
  - LLMs
notes-type: video-note
---
# Pre-training
>[!hint] Step 1: 从互联网获取数据
> hugging faced的数据集构建介绍FineWeb，大约44T数据：https://huggingface.co/spaces/HuggingFaceFW/blogpost-fineweb-v1
> 每个大模型公司都类似的自己的数据集，其目的是获得更多高质量、多样化的文档。

**Common Crawl**，一个07年在互联网上收集数据的组织。

1. URL Filtering
2. Text Extraction
3. Language Filtering
4. Gopher Filtering
5. MinHash Dedup
6. C4 Filters
7. Custom Filters
8. PII Removal
