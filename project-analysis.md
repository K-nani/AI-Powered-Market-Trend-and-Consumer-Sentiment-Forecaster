# AI-Powered Market Trend & Consumer Sentiment Forecaster
## Project Analysis & Architecture Flowcharts

> [!NOTE]
> This is a **Streamlit-based enterprise AI platform** built in Python. It ingests multi-channel consumer data, runs NLP/ML pipelines, and serves 8 interactive dashboards for market intelligence, forecasting, and scenario simulation.

---

## 📁 Project Structure

```
AI-Powered-Market-Trend-and-Consumer-Sentiment-Forecaster/
├── app.py                          ← Command Center (home page)
├── requirements.txt
├── run_app.bat                     ← One-click Windows launcher
├── generate_output_images.py       ← Chart export script
├── generate_ppt.py                 ← PowerPoint builder
│
├── pages/                          ← Streamlit multipage dashboards
│   ├── 1_🌐_Live_Market_Pulse.py
│   ├── 2_🔬_Aspect_Sentiment_Lab.py
│   ├── 3_🧠_Topic_Modeling_BERTopic_LDA.py
│   ├── 4_📈_Deep_Trend_Forecaster.py
│   ├── 5_🏆_Model_Evaluation_Arena.py
│   ├── 6_🤖_RAG_AI_Market_Analyst.py
│   ├── 7_🔮_What_If_Scenario_Simulator.py
│   └── 8_📂_Data_Pipeline_Studio.py
│
├── src/
│   ├── ui_common.py                ← Shared UI components & dark theme CSS
│   ├── data/
│   │   ├── market_data.py          ← Synthetic 104-week time-series generator
│   │   └── benchmark_data.py       ← IEEE paper benchmark tables
│   └── engine/
│       ├── sentiment_analyzer.py   ← VADER + BERT-surrogate SentiEngine
│       ├── aspect_sentiment.py     ← ABSA + 6-emotion extractor
│       ├── topic_modeling.py       ← LDA + BERTopic-style modeler
│       ├── sentitsmixer.py         ← SentiTSMixer PyTorch/NumPy model
│       ├── baselines.py            ← ARIMA, SARIMA + error metrics (MSE/MAPE/MSLE)
│       ├── feature_importance.py   ← Random Forest MDI feature weights
│       └── rag_engine.py           ← FAISS vector DB + Gemini LLM RAG copilot
│
├── tests/
│   └── test_engine.py              ← 9 unit test suites
└── assets/outputs/                 ← Generated chart PNGs for the PPTX
```

---

## 🏛️ Overall System Architecture

```mermaid
flowchart TD
    subgraph SOURCES["📡 Data Sources (Multi-Channel)"]
        S1["🐦 Twitter / X\nSocial Buzz Feed"]
        S2["🛒 Amazon\nVerified Reviews"]
        S3["💬 Reddit\nr/technology, r/smartphones"]
        S4["📰 Financial &\nTech News RSS"]
    end

    subgraph ENGINE["🧠 AI Engine Layer (src/engine/)"]
        E1["SentiEngine\nVADER + BERT Surrogate\nEq 8, 9, 10, 11"]
        E2["AspectSentimentAnalyzer\nABSA: Battery, Build,\nPrice, Perf, Support, UI\n+ 6-Emotion Extraction"]
        E3["LDATopicModeler\nLatent Dirichlet Allocation\nCountVectorizer + sklearn LDA"]
        E4["SemanticBERTopicModeler\nTF-IDF + TruncatedSVD\n+ KMeans c-TF-IDF"]
        E5["SentiTSMixer\nPyTorch (GPU) or NumPy\nTime-Mixing + Feature-Mixing MLPs"]
        E6["Baselines\nARIMA / SARIMA\nMSE / MAPE / MSLE metrics"]
        E7["RandomForest MDI\nFeature Importance\nmixture, rating, sentiment, helpfulness"]
        E8["ReviewRAGIndex\nFAISS IndexFlatIP\nTF-IDF → L2-normalized vectors"]
        E9["MarketCopilot\nGemini 2.5 Flash LLM\nor Offline Synthesis"]
    end

    subgraph DATA["📊 Data Layer (src/data/)"]
        D1["market_data.py\nPRODUCT_CATALOG\n104-week time series generator"]
        D2["benchmark_data.py\nIEEE Access 2025\nExact paper benchmark tables"]
    end

    subgraph UI["🖥️ Streamlit UI (8 Pages)"]
        P0["🚀 app.py\nCommand Center\nKPI Ribbon + Architecture"]
        P1["🌐 Live Market Pulse\nStreaming simulation\nNSI Gauge + Channel Breakdown"]
        P2["🔬 Aspect Sentiment Lab\nRadar Chart\nEmotion Wheel"]
        P3["🧠 Topic Modeling\n2D UMAP Scatter\nTemporal Trends"]
        P4["📈 Deep Trend Forecaster\nSentiTSMixer & Bi-LSTM\n95% Confidence Bands"]
        P5["🏆 Model Evaluation Arena\nBenchmark Matrix\nSentiTSMixer vs ARIMA vs LSTM"]
        P6["🤖 RAG AI Analyst\nNatural Language Q&A\nFAISS Retrieval + Gemini"]
        P7["🔮 What-If Simulator\nPrice / Sentiment shock\nBullwhip Effect Model"]
        P8["📂 Data Pipeline Studio\nCSV Upload\nSynthetic Generator + Export"]
    end

    SOURCES -->|"Simulated corpus\nget_multichannel_review_corpus()"| D1
    D1 -->|"PRODUCT_CATALOG\ngenerate_market_time_series()"| UI
    D2 -->|"Benchmark tables"| P5

    D1 --> E1
    E1 --> E2
    E1 --> E5
    E2 --> P2
    E3 --> P3
    E4 --> P3
    E5 --> P4
    E6 --> P5
    E7 --> P5
    E8 --> P6
    E9 --> P6

    P0 --- P1
    P1 --- P2
    P2 --- P3
    P3 --- P4
    P4 --- P5
    P5 --- P6
    P6 --- P7
    P7 --- P8
```

---

## 🔄 Core Data Pipeline Flow

```mermaid
flowchart TD
    A["User selects Product\n(Electronics / EV / Fashion)"] --> B["generate_market_time_series(product_id)\n104 weeks of weekly data"]

    B --> B1["Sentiment waves\n(sin/cos oscillators + noise)"]
    B --> B2["Rating waves (R)\n[1.0 – 5.0]"]
    B --> B3["Helpfulness index (H)\n[1.0 – 5.0]"]
    B --> B4["Launch & holiday surges"]

    B1 & B2 & B3 -->|"Eq 11: SC = (R × S × H)^(1/3)"| C["Cumulative Sentiment\nMixture SC"]
    C -->|"sentiment_boost"| D["Actual Sales\n(base + seasonal + surge) × boost"]

    D --> E1["SentiTSMixer Prediction\n±2.5% noise"]
    D --> E2["Bi-LSTM Prediction\n+8% lag on peaks"]
    D --> E3["ARIMA Baseline\n+28% lag, misses sentiment"]

    D & E1 & E2 & E3 --> F["DataFrame (104 rows)\ntimestamp, NSI, S, R, H, SC,\nbuzz_volume, actual_sales,\nsentitsmixer_pred, bilstm_pred, arima_pred"]

    F --> G["80% Train / 20% Test Split"]
    G --> H["Streamlit Dashboard Visualizations"]
```

---

## 🧬 Sentiment Analysis Pipeline (Dual Engine)

```mermaid
flowchart TD
    IN["Raw Review Text\n+ Star Rating (R)\n+ Helpfulness Votes"] --> VADER["VADER Analyzer\npolarity_scores()\ncompound ∈ [-1, +1]"]
    IN --> BERT["BERT Surrogate Classifier\nSoftmax logit calibration\n{neg, neu, pos} probabilities"]

    VADER -->|"Eq 8: Sn = (1+Sn)/2"| ZO["Sentiment [0, 1]"]
    BERT -->|"p_pos + 0.5 × p_neu"| ZO

    ZO -->|"Eq 9: S = 1 + [(x-min)/(max-min)] × 4"| NS["Normalized Sentiment S\n[1.0 – 5.0]"]

    IN -->|"helpfulness votes"| H["Eq 10: H = 1 + [(v-min)/(max-min)] × 4\nNormalized Helpfulness H [1.0 – 5.0]"]

    NS & H & IN -->|"Eq 11: SC = (R × S × H)^(1/3)"| SC["Cumulative Mixture SC\n(Key SentiTSMixer Feature)"]

    SC --> OUT["Review Record Output\n{rating, VADER compound,\nBERT probabilities, S, H, SC}"]

    style VADER fill:#1e3a5f,color:#93c5fd
    style BERT fill:#3b1f5e,color:#c4b5fd
    style SC fill:#1a4731,color:#6ee7b7
```

---

## 🔬 Aspect-Based Sentiment Analysis (ABSA)

```mermaid
flowchart LR
    TEXT["Customer Review Text"] --> SPLIT["Sentence Splitting\nre.split([.!?])"]

    SPLIT --> MATCH["Lexicon Matching\nper Aspect"]

    MATCH --> A1["🔋 Battery & Power\n(battery, charging, drain...)"]
    MATCH --> A2["🏗️ Build Quality & Design\n(build, titanium, sturdy...)"]
    MATCH --> A3["💰 Price & Value\n(price, expensive, worth...)"]
    MATCH --> A4["⚡ Performance & Speed\n(fast, lag, processor, fps...)"]
    MATCH --> A5["📦 Customer Support\n(shipping, warranty, return...)"]
    MATCH --> A6["📱 Software & Usability\n(ios, update, bug, ui...)"]

    A1 & A2 & A3 & A4 & A5 & A6 -->|"VADER compound per\nmatched sentences"| SCORE["Aspect Scores\n[-1, +1] → normalized [1, 5]\nLabel: Positive / Neutral / Negative"]

    TEXT --> EMOTION["Emotion Lexicon Matching"]
    EMOTION --> JOY["😄 Joy"]
    EMOTION --> TRUST["🛡️ Trust"]
    EMOTION --> ANTP["🔮 Anticipation"]
    EMOTION --> ANGER["😠 Anger"]
    EMOTION --> SAD["😢 Sadness"]
    EMOTION --> DGST["🤢 Disgust"]

    SCORE --> RADAR["Polar Radar Chart\n(Dashboard Page 2)"]
    JOY & TRUST & ANTP & ANGER & SAD & DGST --> WHEEL["Emotion Wheel\n(Dashboard Page 2)"]
```

---

## 🧠 Topic Modeling Engine (LDA + BERTopic)

```mermaid
flowchart TD
    DOCS["Consumer Review Corpus\n(20+ reviews per product)"]

    subgraph LDA_PIPELINE["LDA Pipeline (sklearn)"]
        L1["CountVectorizer\nBow Matrix (max 1000 features)"]
        L2["LatentDirichletAllocation\nn_topics=5, batch learning"]
        L3["Doc-Topic Distributions\n+ Top-10 Keywords per Topic"]
        DOCS --> L1 --> L2 --> L3
    end

    subgraph BERTOPIC_PIPELINE["BERTopic-style Pipeline (c-TF-IDF)"]
        B1["TF-IDF Vectorizer\nbigrams, max 1500 features"]
        B2["TruncatedSVD\nDimensionality Reduction → 2D"]
        B3["KMeans Clustering\nn_clusters=3 (default)"]
        B4["c-TF-IDF\nAggregate cluster TF-IDF scores\nTop-8 Keywords per Cluster"]
        B5["2D Scatter Embeddings\n(x, y coordinates for UMAP plot)"]
        DOCS --> B1 --> B2 --> B3 --> B4
        B2 --> B5
    end

    L3 -->|"Topic Names &\nKeyword Bars"| VIZ1["LDA Topic Visualization\n(Dashboard Page 3)"]
    B4 & B5 -->|"2D Cluster Map\n+ Temporal Trends"| VIZ2["BERTopic UMAP Scatter\n(Dashboard Page 3)"]

    DOCS -->|"timestamps"| TEMPORAL["Temporal Topic Trends\nWeekly group-by aggregation\nper topic cluster"]
    TEMPORAL --> VIZ2
```

---

## 📈 SentiTSMixer Forecasting Architecture

```mermaid
flowchart TD
    subgraph INPUT["Input Preparation"]
        X["Multivariate Time Series\nShape: (seq_len=8, n_features=4)\nFeatures: Sales, NSI, Rating, Buzz"]
        W["Feature Weights (MDI)\nfrom RandomForest\nmixture=0.91, helpfulness=0.04..."]
    end

    X & W -->|"Align Stage\nX = X × feature_weights"| ALIGN["Aligned Input\n(Weighted Feature Tensor)"]

    subgraph TSMIXER_LAYER["TSMixer Layer (×2 stacked)"]
        N1["LayerNorm 1"]
        TM["Time-Mixing MLP\nEq 1: Xc = W1 · ReLU(W0 · Xc)\nacross T dimension per channel"]
        R1["Residual Add\nEq 3: X = X + TimeMix(X)"]
        N2["LayerNorm 2"]
        FM["Feature-Mixing MLP\nEq 2: Xt = V1 · ReLU(V0 · Xt)\nacross C dimension per timestep"]
        R2["Residual Add\nEq 4: X = X + FeatMix(X)"]
    end

    ALIGN --> N1 --> TM --> R1 --> N2 --> FM --> R2

    R2 -->|"Temporal Projection\nLinear: seq_len → forecast_horizon"| PROJ["Forecast Output\nShape: (horizon=4, n_features=4)"]

    PROJ --> PRED["Demand Predictions\n12-24 Week Horizon\n95% Confidence Bands"]

    subgraph FALLBACK["Execution Mode"]
        T1["PyTorch (GPU/CPU)\nSentiTSMixerTorch\nAdam + StepLR"]
        T2["NumPy Fallback\nSentiTSMixerNumPy\nZero-dependency"]
    end

    PRED --> CHART["Deep Trend Forecaster\nDashboard Page 4"]

    style TM fill:#1e3a5f,color:#93c5fd
    style FM fill:#3b1f5e,color:#c4b5fd
```

---

## 🤖 RAG (Retrieval-Augmented Generation) Pipeline

```mermaid
sequenceDiagram
    participant U as User
    participant P6 as Page 6 Dashboard
    participant FAI as FAISS Index<br/>(ReviewRAGIndex)
    participant GEM as Gemini 2.5 Flash<br/>(MarketCopilot)
    participant OFF as Offline Synthesis<br/>(Fallback)

    U->>P6: Types market question<br/>"Why is battery sentiment declining?"

    P6->>FAI: build_index(reviews)<br/>TF-IDF vectorize → L2-normalize → IndexFlatIP.add()

    P6->>FAI: retrieve(query, top_k=5)<br/>TF-IDF query → FAISS.search() cosine similarity

    FAI-->>P6: Top-5 reviews with similarity scores

    alt Gemini API Key provided
        P6->>GEM: Structured prompt with<br/>reviews as context
        GEM-->>P6: Executive analysis:<br/>1. Direct Answer<br/>2. Customer Evidence<br/>3. Forecast Implications<br/>4. Strategic Recommendations
    else No API Key (Offline Mode)
        P6->>OFF: _offline_contextual_synthesis()
        OFF-->>P6: Heuristic analysis:<br/>avg ratings, pos/neg bullets,<br/>supply chain implications
    end

    P6-->>U: Market Intelligence Answer<br/>+ Retrieved Evidence Cards
```

---

## 🏆 Model Evaluation & Benchmarking

```mermaid
flowchart LR
    subgraph DATASETS["IEEE Access 2025 Datasets"]
        DS1["Magazine Subscriptions\n89,689 reviews"]
        DS2["Amazon Fashion\n882,403 reviews"]
        DS3["Cell Phones\n10,053,882 reviews"]
    end

    subgraph MODELS["Competing Models"]
        M1["ARIMA\nStatistical baseline"]
        M2["SARIMA\nSeasonal ARIMA"]
        M3["LSTM\nDeep Learning"]
        M4["Modified variants\n(Ghosh et al. 2024)"]
        M5["SentiTSMixer (BERT)\n⭐ Proposed"]
        M6["SentiTSMixer (VADER)\n⭐ Proposed"]
    end

    subgraph METRICS["Error Metrics (Eq 5, 6, 7)"]
        ERR1["MSE\n(1/n)Σ(Y-Ŷ)²"]
        ERR2["MSLE\n(1/n)Σ(log(Y+1)-log(Ŷ+1))²"]
        ERR3["MAPE\n(1/n)Σ|Y-Ŷ|/|Y| × 100"]
    end

    DATASETS --> MODELS
    MODELS --> METRICS

    METRICS -->|"Results"| RES["SentiTSMixer (BERT) wins:\nCell Phones MAPE: 18.2% vs ARIMA 932%\n65-99% error reduction over baselines"]

    subgraph RF_MDI["Random Forest MDI\n(Feature Importance)"]
        F1["Mixture SC → most important\n(BERT: 0.91 on Cell Phones)"]
        F2["Helpfulness H → 2nd most\n(VADER: 0.86 on Cell Phones)"]
        F3["Rating R & Sentiment S → smaller"]
    end

    RES --> RF_MDI
    RF_MDI --> WEIGHTS["Feature weights feed\nSentiTSMixer Align Stage"]
```

---

## 🔮 What-If Scenario Simulator Logic

```mermaid
flowchart TD
    USER["User Inputs\nPrice Δ%, Sentiment shock,\nViral buzz multiplier"] --> CALC

    subgraph CALC["Scenario Calculations"]
        SC1["Demand Impact\nbase × (1 + price_elasticity × price_Δ)\n× sentiment_multiplier\n× buzz_factor"]
        SC2["Revenue Delta\nΔ_units × unit_price"]
        SC3["Bullwhip Effect\norder_variance / demand_variance\n(supply chain amplification ratio)"]
    end

    SC1 & SC2 & SC3 --> VIZ["Scenario Comparison Charts\nBase vs Shock vs Recovery"]
    VIZ --> INS["Strategic Insights\nInventory buffer recommendations"]
```

---

## 🖥️ UI Rendering & Navigation Flow

```mermaid
flowchart TD
    START["streamlit run app.py"] --> SETUP["setup_page()\nst.set_page_config\napply_enterprise_styling()\n(dark glassmorphic CSS)"]

    SETUP --> SIDEBAR["render_sidebar()\nProduct selector\nNLP engine radio\nChannel multiselect\nGemini API key input"]

    SIDEBAR -->|"config dict"| TICKER["render_ticker()\nLIVE PULSE animated bar"]
    TICKER --> BANNER["render_banner()\nHero gradient header"]

    BANNER --> KPI["4-Column KPI Ribbon\nformat_metric_card()\nglassmorphic HTML cards"]

    KPI --> CONTENT["Page-Specific Content\nPlotly charts / DataFrames\nInteractive widgets"]

    SIDEBAR -->|"sidebar nav"| NAV["Streamlit Multipage Navigation\n/pages/*.py auto-discovered"]

    NAV --> P1["Page 1: Live Market Pulse\nauto-refresh simulation"]
    NAV --> P2["Page 2: Aspect Sentiment Lab\nradar + text tester"]
    NAV --> P3["Page 3: Topic Modeling\nLDA + BERTopic tabs"]
    NAV --> P4["Page 4: Deep Trend Forecaster\nSentiTSMixer train + predict"]
    NAV --> P5["Page 5: Model Evaluation Arena\nbenchmark tables + MDI bars"]
    NAV --> P6["Page 6: RAG AI Market Analyst\nFAISS query + Gemini Q&A"]
    NAV --> P7["Page 7: What-If Simulator\nscenario sliders"]
    NAV --> P8["Page 8: Data Pipeline Studio\ncsv upload + export"]
```

---

## 🧪 Test Coverage Map

```mermaid
flowchart LR
    TESTS["tests/test_engine.py\n9 Test Suites"] --> T1["SentiTSMixer Tensor\nShape preservation\nTraining convergence"]
    TESTS --> T2["Eq 8 — map_vader_to_zero_one\nCompound [-1,+1] → [0,1]"]
    TESTS --> T3["Eq 9 — normalize_sentiment_1_to_5\nMapping to [1, 5] scale"]
    TESTS --> T4["Eq 10 — normalize_helpfulness\nVotes → [1, 5] scale"]
    TESTS --> T5["Eq 11 — cumulative_mixture\nGeometric mean SC"]
    TESTS --> T6["MSE / MAPE / MSLE\nError metric accuracy"]
    TESTS --> T7["LDA & BERTopic\nSemantic extraction"]
    TESTS --> T8["FAISS Indexing\nTop-k similarity retrieval"]
    TESTS --> T9["ABSA Engine\nAspect detection accuracy"]
```

---

## 🛠️ Technology Stack Summary

| Layer | Technology | Role |
|---|---|---|
| **Web Framework** | Streamlit ≥ 1.35 | 8 interactive dashboards, sidebar controls |
| **Visualization** | Plotly ≥ 5.22 | Line, radar, scatter, bar, donut charts |
| **NLP — Lexical** | VADER Sentiment | Rule-based compound scores for social text |
| **NLP — Transformer** | BERT Surrogate (custom softmax) | 3-class probability sentiment engine |
| **Topic Modeling** | sklearn LDA + TF-IDF + KMeans | LDA + BERTopic-style c-TF-IDF clustering |
| **Deep Learning** | PyTorch ≥ 2.2 (+ NumPy fallback) | SentiTSMixer Time-Mixing + Feature-Mixing MLPs |
| **Statistical Models** | statsmodels ARIMA / SARIMA | Baseline forecasting comparison |
| **Feature Engineering** | scikit-learn RandomForest MDI | Feature importance weights for Align Stage |
| **Vector Search** | FAISS-CPU ≥ 1.8 | Dense cosine-similarity review retrieval |
| **Generative AI** | Google Gemini 2.5 Flash (google-genai) | RAG synthesis + conversational Q&A |
| **Data Layer** | Pandas + NumPy | 104-week synthetic time-series generation |
| **Reporting** | python-pptx + matplotlib | Automated PPTX generation |

---

> [!TIP]
> **Key Innovation:** The `sentiment_mixture_SC` feature — the geometric mean of normalized Rating (R), Sentiment (S), and Helpfulness (H) — is the single most important predictor in the SentiTSMixer Align Stage, contributing up to **91.4% of feature importance** on the Cell Phones dataset, explaining the massive 65–99% MAPE reduction over ARIMA baselines.

> [!IMPORTANT]
> The application runs **100% offline** without a Gemini API key. The RAG engine falls back to a structured heuristic synthesis engine. Enter a Gemini API key in the sidebar to enable full conversational LLM generation.
