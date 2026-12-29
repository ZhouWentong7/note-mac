---
B站: https://www.bilibili.com/video/BV16cNEeXEer/?spm_id_from=333.1007.top_right_bar_window_default_collection.content.click&vd_source=69a3eecb8fce5149ffe1597cbbfc9364
tags:
  - LLMs
notes-type: video-note
---
# Pre-training

## Step 1: 从互联网获取数据
>[!hint] 数据集
> hugging faced的数据集构建介绍FineWeb，大约44T数据：https://huggingface.co/spaces/HuggingFaceFW/blogpost-fineweb-v1
> 每个大模型公司都类似的自己的数据集，其目的是获得更多高质量、多样化的文档。

**Common Crawl**，一个07年在互联网上收集数据的组织。

1. URL Filtering
	1. 对恶意、垃圾等网站进行排除
2. Text Extraction
	1. 所有网页只存储了HTML，对HTML和CSS代码进行过滤，只保留文本
3. Language Filtering
	1. FineWeb主要收集英文文本
4. Gopher Filtering
5. MinHash Dedup
6. C4 Filters
7. Custom Filters
8. PII Removal
	1. 移除个人信息



## Step 2： Tokenization

**将文本转化为符号的过程称之为分词**。

输入到神经网络的文本需要对文本进行序列化。但受限于计算资源和网络特性，我们希望得到词汇的符号大小与产生的序列长度的折中，如使用字节对编码算法。

对连续出现的编码组合成一个新的编码，并迭代运行改算法，减少文本编码后的长度，同时增加符号大小。

>[!note] 字节对编码
>字节对编码（Byte Pair Encoding，BPE），最初是无损压缩算法，现在广泛用作大模型子词分词器。
>
> - **训练**：初始是单字符 / 字节；反复统计相邻符号对频率，贪心合并最高频一对为新词元，记录有序合并规则，直到词表达到目标大小。
> - **编码**：按合并优先级顺序对文本执行合并，切分为子词序列；解码反向还原。
> - **特点**：高频片段合并成一个 token，低频、生僻词拆成多个子词，缓解未登录词问题；字节级 BPE 以 256 个字节为基础，理论上可以表示任意文本。
 