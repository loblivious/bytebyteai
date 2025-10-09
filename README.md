# 🧠 LLM 筆記

## Part 1. LLM 概述
大型語言模型（Large Language Model, LLM）是一種基於 Transformer 架構的 AI 模型，  
能夠理解與生成自然語言文字。透過龐大的語料訓練，它具備以下核心能力：

- 語言理解（Language Understanding）  
- 語言生成（Text Generation）  
- 對話與推理（Conversational Reasoning）  
- 指令跟隨（Instruction Following）  

---

## Part 2. LLM 建構流程總覽
> 🧩 **圖示：LLM Pipeline（從資料到部署）**
```mermaid
graph TD
    A[📚 Data Preparation] --> B[🔤 Tokenization]
    B --> C[🧱 Model Architecture - Transformer]
    C --> D[⚙️ Pre-training]
    D --> E[🎯 Post-training - SFT and RLHF]
    E --> F[🧠 Inference]
    F --> G[📊 Evaluation]
    G --> H[🚀 Deployment & Monitoring]
    
    subgraph Data
    A
    end
    subgraph Model
    B --> C --> D --> E
    end
    subgraph Ops
    F --> G --> H
    end
```

1. Data Preparation  
2. Tokenization  
3. Model Architecture  
4. Model Training (Pre-training)  
5. Post-training (SFT + RLHF)  
6. Inference  
7. Evaluation  
8. Deployment & Monitoring  

---

## Part 3. 資料準備 (Data Preparation)
### 資料來源
- 網頁爬取（Common Crawl, Wikipedia, Books, Code）
- 專業文本（學術論文、技術文件）
- 多語言與多模態資料

### 資料清洗與過濾
- 去重（Deduplication）
- 去除低品質或重複內容
- 過濾有害或偏見內容（Toxic content filtering）

### 資料比例設計
- Text / Code / Dialogue / Multilingual balance  
- 使用 JSONL、Arrow、TFRecord 格式儲存

> 📊 **圖示：Data Processing Pipeline**
```mermaid
graph TD
    A[Raw Data from Internet] --> B[Data Crawling]
    B --> C[Data Cleaning]
    C --> D[Deduplication]
    D --> E[Toxic and Low Quality Filtering]
    E --> F[Formatting and Sharding]
    F --> G[Dataset Storage - JSONL or TFRecord]
```

---

## Part 4. 分詞與 Tokenization
### 為何不使用 word-level 或 char-level？
- **Word-level**：詞彙量巨大 → 訓練代價高  
- **Character-level**：序列過長 → 計算成本高  
- **Subword-level**：折衷方案，兼顧泛化與效率

### 常見演算法
- **BPE (Byte Pair Encoding)** — GPT、OpenAI 模型使用  
- **SentencePiece / UnigramLM** — Google T5  
- **Byte-level BPE** — 支援所有語言與符號

### 推論階段
將輸入文字 → token → id → embedding → 模型輸入  

> 🧩 **圖示：Tokenization → Embedding → Model Input**
```mermaid
graph TD
    A[Raw Text Input] --> B[Tokenization]
    B --> C[Token IDs]
    C --> D[Embedding Layer]
    D --> E[Vector Representation]
    E --> F[Model Input Sequence]
```

---

## Part 5. 模型架構 (Model Architecture)
> ⚙️ **圖示：Transformer Decoder 架構**
```mermaid
graph TD
    A[Input Tokens] --> B[Token Embedding]
    B --> C[+ Positional Encoding]
    C --> D[Masked Multi-Head Self-Attention]
    D --> E[Add & Norm]
    E --> F[Feed Forward Network]
    F --> G[Add & Norm]
    G --> H[Output Embedding → Softmax → Next Token Probabilities]

    subgraph Transformer Block
    D --> E --> F --> G
    end
```

Transformer 是 LLM 的核心，由以下組件構成：

- **Self-Attention**：讓每個 token 理解上下文  
- **Multi-Head Attention**：同時捕捉多種語義關聯  
- **Feed-Forward Network**：非線性特徵轉換  
- **Residual Connection + Layer Normalization**：穩定訓練  
- **Positional Encoding**：加入位置信息以保持序列順序  
- **Decoder-only 架構**：GPT 系列僅使用 masked self-attention  

---

## Part 6. 模型訓練 (Pre-training)
### 目標
- 預測「下一個 token」(Next Token Prediction)
- 損失函數：Cross-Entropy Loss

### 技術要點
- Optimizer：AdamW + Weight Decay  
- Learning Rate Scheduler：Warmup → Cosine Decay  
- 混合精度訓練：FP16 / BF16  
- 分散式訓練：
  - Data Parallelism
  - Model Parallelism
  - Pipeline Parallelism

### 框架
- DeepSpeed
- Megatron-LM
- PyTorch FSDP  

> 📈 **圖示：Loss Curve 與 Learning Rate Schedule**
```mermaid
graph TD
    A[Training Start] --> B[Warmup Phase - Increasing LR]
    B --> C[Main Training - Stable LR]
    C --> D[Decay Phase - Cosine Decrease]
    D --> E[Training End]
    F[Loss Decreasing Over Time] --> C
```

---

## Part 7. 後訓練階段 (Post-training)

### (1) Supervised Fine-Tuning (SFT)
- 將模型從「補全文」轉換為「指令跟隨」
- 資料格式：`<prompt, response>`  
- 高品質人工標註資料（專家撰寫）  
- 訓練過程與 pre-training 相同，但資料量較少  

---

### (2) Reinforcement Learning from Human Feedback (RLHF)
> 🎯 **圖示：RLHF Pipeline (SFT → Reward Model → PPO)**
```mermaid
graph TD
    A[Pretrained LLM] --> B[SFT - Supervised Fine-Tuning]
    B --> C[Trained SFT Model]
    C --> D[Generate Responses for Prompts]
    D --> E[Human Feedback Ranking]
    E --> F[Train Reward Model]
    F --> G[PPO - Reinforcement Learning]
    G --> H[Final Aligned LLM]

    subgraph Human Feedback Loop
    D --> E --> F
    end

    subgraph RLHF
    C --> D
    F --> G --> H
    end
```

三階段流程：

1. **SFT Model**：建立初版可指令回應模型  
2. **Reward Model (RM)**：訓練評分模型，學習人類偏好  
3. **RL with PPO**：使用「近端策略優化」（PPO）演算法，讓模型生成更符合人類偏好的回答

**目的：**
- 生成正確、安全、禮貌且有幫助的回覆  
- 提升 alignment（與人類價值一致性）  

---

## Part 8. 推論階段 (Inference & Sampling)

### Sampling 策略
- **Temperature Sampling**：控制創造性（0 = 確定、1 = 多樣化）
- **Top-k Sampling**：只從前 k 個高機率 token 中選取
- **Top-p (Nucleus) Sampling**：從累積機率 p 內的 token 中隨機選取  
- **Beam Search**：用於封閉任務（翻譯、摘要）

### 效能優化
- **KV Cache**：避免重複運算長序列  
- **模型壓縮**：
  - 量化（INT8, FP16）
  - 蒸餾（Distillation）
  - 剪枝（Pruning）  

### 部署框架
- vLLM  
- TensorRT-LLM  
- DeepSpeed-Inference  

> ⚡ **圖示：Inference Pipeline**
```mermaid
graph TD
    A[User Prompt] --> B[Tokenizer]
    B --> C[Model Inference]
    C --> D[Sampling Method - Top K or Top P]
    D --> E[Generate Token]
    E --> F[Detokenization]
    F --> G[Final Text Output]
```

---

## Part 9. 模型評估 (Evaluation)

### Offline Evaluation
- 使用靜態資料集評估模型準確性
- 常見基準：
  - MMLU（知識理解）
  - HellaSwag（常識推理）
  - ARC（科學推理）
  - TruthfulQA（事實準確度）

### Online Evaluation
- A/B 測試（與其他模型比較）
- 人類評估（Pairwise ranking, Likert scale）
- 群眾外包評估（Crowdsourcing）

---

## Part 10. 部署與監控 (Deployment & LLMOps)

### 模型管理
- 版本控制：Weights & Biases, MLflow  
- 模型壓縮與分片（Sharding）

### Serving 架構
- Batching 請求  
- GPU 資源分配  
- 多模型權重快取

### 監控與安全
- Latency / Throughput 監控  
- Hallucination 偵測  
- Prompt Injection 防禦  
- 用戶回饋收集與自動再訓練流程  

> 🧭 **圖示：LLMOps Pipeline（Train → Eval → Deploy → Monitor）**
```mermaid
graph TD
    A[Data and Model Preparation] --> B[Training]
    B --> C[Evaluation]
    C --> D[Deployment]
    D --> E[Monitoring and Feedback]
    E --> F[Continuous Improvement Loop]
    F --> B
```

---

## Part 11. 未來延伸與研究方向
- **Mixture of Experts (MoE)**：提升參數效率  
- **Multimodal LLM**：整合文字 + 圖像 + 語音  
- **Memory-Augmented LLM**：引入外部記憶（RAG、Tool use）  
- **Constitutional AI**：讓模型依據人類價值自我修正  

---
