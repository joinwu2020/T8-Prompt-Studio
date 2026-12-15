# T8 Prompt Studio 2026/12/15

讓 [comfyui-minimax-h3-prompt-enhancer-T8](https://github.com/T8mars/comfyui-minimax-h3-prompt-enhancer-T8) 節點**脫離 ComfyUI 單獨運行**的 Gradio WebUI。

不用開 ComfyUI，也不用排 ComfyUI 的單線佇列。每個提示詞增強器各一個分頁，可以同時執行。可以存多組 API 來源（LM Studio、llama-server、NVIDIA、Strata…），也可以用本地 llama.cpp 跑 GGUF，每個分頁各自選要用哪一組。

| 分頁 | 用途 | 輸出 |
|---|---|---|
| ⚙ API 來源 | 管理多組 API / 本地 GGUF / Strata 來源，以及 llama-server、模型目錄與並行數 | — |
| MiniMax H3 | MiniMax-H3 視頻提示詞（T2VA / I2VA / FL2VA / L2VA / Ref2VA / Hybrid） | enhanced_prompt |
| Music 3 | MiniMax Music 3 歌詞與音樂描述 | lyrics、music_caption、payload JSON、報告 |
| YuE2 | YuE2 風格、歌詞與 ABC 樂譜 | style、lyrics、abc、請求 JSON、報告 |
| Qwen Image 2.1 | 文生圖，或 1–10 張圖的圖像編輯提示詞 | rewritten_prompt、wh_ratio、請求 JSON、報告 |
| H3 Image | MiniMax H3 Image 文生圖，或 1–16 張圖的圖像編輯提示詞（節點 1.41+） | expanded_prompt、aspect_ratio、official_json、報告 |
| HappyWan | HappyWan 視頻提示詞（文字、參考圖、首尾幀、編輯、延長；可設提示詞條數、每段鏡頭數與總字數）（節點 1.46+，1.47 參數已對應） | enhanced_prompt、settings、bindings、segments、報告 JSON |
| MOSS Image | MOSS Image 的 Caption / Layout 提示詞（節點 1.36+） | positive_prompt、width、height、draft_json、報告 |

> [!IMPORTANT]
> 本專案只是 T8 節點的**外部啟動介面**，不包含、也不散布節點的任何程式碼、模板庫或預覽圖。
> T8 節點的版權屬於 T8mars（All rights reserved），請從[官方 repo](https://github.com/T8mars/comfyui-minimax-h3-prompt-enhancer-T8) 自行安裝並遵守其授權條款。
> 本專案與 T8mars、MiniMax、ByteDance、NVIDIA、Gradio 皆無隸屬關係。

---

## 特色

- **不需要 ComfyUI**：直接呼叫節點的 Python 函式，ComfyUI 相關模組以替身代替。
- **可同時執行**：各分頁、多個請求同時送出，不會互相排隊（本地 GGUF 例外，見下方說明）。
- **多組 API 來源**：可存多組來源，每個分頁各自挑選，分頁上會顯示目前這組是 🖥️ 本地、☁️ API 還是 🔗 Strata。
- **儲存防呆**：來源的類型和欄位對不上時（例如類型是本地 GGUF 卻填了 API 網址）會拒絕儲存並說明原因；舊設定檔中不一致的來源會標示「⚠ 設定不一致」。
- **與 ComfyUI 節點一致**：各分頁直接呼叫節點的 `execute`，走和 ComfyUI 完全相同的前處理（定向 Skill、風格、Prompt Relay、渠道合併）；所有預設值都從節點讀取，不寫死在 WebUI。節點新增了 WebUI 還沒對應的參數時，啟動時終端機會列出 `[相容]` 提醒。
- **跟著節點更新**：腳本執行時才從節點資料夾讀取程式碼。節點 `git pull` 後重開即是新版。常數改名或參數刪除時會自動降級，並在終端機提示 `[相容]`，不會整個無法啟動。節點新增的模組（例如 H3 Image、MOSS Image）不存在時，對應分頁會自動隱藏。
- **H3 三欄介面**：左欄點選 T8 模板（約 300 個，可搜尋）、中欄填參考資料、右欄顯示模板說明與預覽 GIF，以點選清單取代下拉選單。
- **外掛 MD 規範**：把自己的風格規範 `.md` 放進 `h3_rules/`，勾選後會比照 T8 模板的結構送進 system 訊息，並綁定你的提示詞、自動抽出待填欄位。
- **預覽完整請求**：每個分頁都能檢視實際送給 LLM 的完整內容（模板 + 規範 + 提示詞），預覽時不送出、不耗 token。

---

## 需求

| 項目 | 說明 |
|---|---|
| Python | 3.10 以上（已測試 3.12、3.13） |
| T8 節點 | 必須先安裝 [comfyui-minimax-h3-prompt-enhancer-T8](https://github.com/T8mars/comfyui-minimax-h3-prompt-enhancer-T8)；已測試 1.47.3 |
| ComfyUI | **不需要啟動**。節點裝在 `ComfyUI/custom_nodes/` 底下時，本地 GGUF 預設讀取 `ComfyUI/models/LLM` |
| LLM | 擇一或多組：OpenAI 相容 API（LM Studio、llama-server、vLLM、NVIDIA…）、本地 llama.cpp、Strata、貞貞平價小屋、貞貞的 AI 工坊 |

### Python 函式庫

| 套件 | 用途 |
|---|---|
| `gradio` (>= 4.44) | 網頁介面（已測試 6.x） |
| `numpy` | 圖片轉成節點使用的陣列格式 |
| `pillow` | 讀取上傳的圖片 |
| `requests` | 呼叫 LLM API（節點本身也使用） |

選用（只有用到該功能才需要）：

| 套件 / 程式 | 何時需要 |
|---|---|
| `llama-server`（[llama.cpp v1.1.1](https://github.com/ggml-org/llama.cpp/releases/tag/v1.1.1) 以上） | 使用「本地 GGUF」來源時。**建議用這個**，在設定頁填入路徑即可 |
| `llama-cpp-python` | 本地 GGUF 的備援。預設停用，因為 Windows 上常因缺少 `llama.dll` 而無法載入 |

---

## 安裝

### 1. 安裝 T8 節點

已經在 ComfyUI 裡裝過就跳過這步。

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/T8mars/comfyui-minimax-h3-prompt-enhancer-T8.git
```

### 2. 下載本專案

到 [Releases](https://github.com/joinwu2020/T8-Prompt-Studio/releases) 下載最新的 `T8_Prompt_Studio_v….zip`。zip 裡只有要放進節點資料夾的檔案，可以整包解壓到節點資料夾。

不要把本 repo 整個 clone 進節點資料夾，也不要複製本 repo 的 `README.md` 和 `.gitignore`（原因見下方）。

### 3. 把本專案的檔案放進節點資料夾

```text
comfyui-minimax-h3-prompt-enhancer-T8/
├─ nodes.py              ← T8 節點原有檔案
├─ h3_image.py           ← T8 節點原有檔案
├─ ...
├─ t8_webui.py           ← 本專案
├─ t8_boot.py            ← 本專案
├─ start_t8_webui.bat    ← 本專案（Windows 雙擊啟動）
└─ requirements-webui.txt ← 本專案
```

必須放在節點資料夾內。腳本會以自己所在的位置當作節點資料夾，**不需要設定任何路徑**。

這四個檔案不在 T8 的 repo 裡，所以不會影響 `git pull` 更新節點，節點更新也不會覆蓋它們。

> [!WARNING]
> **只放這四個檔案。** T8 節點本身就有 `README.md` 和 `.gitignore`（由 git 追蹤）。若用本專案的同名檔覆蓋，之後 `git pull` 會出現
> `Your local changes to the following files would be overwritten by merge` 而無法更新節點。
>
> 已經覆蓋的話，在節點資料夾執行下面這行還原，再 `git pull`：
>
> ```bash
> git checkout -- README.md .gitignore
> ```

想讓 `git status` 不顯示這幾個檔案與本機設定，請寫進節點的 `.git/info/exclude`（只影響本機，不會改到節點的 `.gitignore`）：

```text
t8_webui.py
t8_boot.py
start_t8_webui.bat
requirements-webui.txt
T8_Prompt_Studio_README.md
.t8_webui.local.json
h3_rules/
```

### 4. 安裝 Python 函式庫

```bash
cd comfyui-minimax-h3-prompt-enhancer-T8
python -m pip install -r requirements-webui.txt
```

建議使用獨立的虛擬環境：

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS / Linux
python -m pip install -r requirements-webui.txt
```

> [!NOTE]
> 也可以直接用 ComfyUI 的 Python 環境。`numpy`、`pillow`、`requests` 通常已經裝好，只需要另外安裝 `gradio`。
> 安裝前建議先用 `python -m pip install gradio --dry-run` 確認不會升級或降級 `numpy`、`pydantic` 等 ComfyUI 其他節點依賴的套件。

---

## 啟動

```bash
python t8_webui.py
```

Windows 也可以直接雙擊 `start_t8_webui.bat`。

啟動後會自動開啟瀏覽器 `http://127.0.0.1:7861`。

| 參數 | 說明 |
|---|---|
| `--port 7862` | 改用其他埠號 |
| `--host 0.0.0.0` | 讓區網其他電腦連線（介面沒有登入驗證，請自行注意網路安全） |
| `--no-browser` | 啟動時不自動開啟瀏覽器 |

---

## API 來源

第一次使用先到「⚙ API 來源」新增來源。可以存多組，用「＋ 新增」「複製」「★ 設為預設」「刪除」管理，按「💾 儲存此來源」後立即生效。各分頁上方的「API 來源」清單可以各自挑選，選項下方會顯示這組的類型與模型。按「🔌 測試連線」會列出服務提供的模型。

### OpenAI 相容（LM Studio / llama-server / vLLM / NVIDIA）

| 欄位 | 範例 |
|---|---|
| Base URL | `http://192.168.0.53:1234/v1/chat/completions`（可含或不含 `/chat/completions`） |
| 模型 ID | `gemma-4-12b` |
| API Key | LM Studio 不驗證，填任意值即可 |

NVIDIA 的 Base URL 是 `https://integrate.api.nvidia.com/v1/chat/completions`，模型 ID 要含組織名稱，例如 `deepseek-ai/deepseek-v4.1-flash`。

H3 的 Ref2VA、Qwen Image 與 H3 Image 的圖像編輯會把參考圖以 base64 送出，請使用支援視覺輸入的模型。

### 自己跑 llama-server 當 API（例：Qwen4-35B-A3B）

節點內建的本地 GGUF 只能用固定的啟動參數。像 Qwen4-35B-A3B 這種需要新版 llama.cpp 和特殊參數的模型，建議自己開 llama-server，再用「OpenAI 相容」來源連過去。

1. 下載 [llama.cpp v1.1.1](https://github.com/ggml-org/llama.cpp/releases/tag/v1.1.1)（build b12977，已包含 Qwen4 支援；Qwen4 至少需要 b12971）。RTX 50 系列選 `llama-…-bin-win-cuda-13.5-x64.zip`，再加上 `cudart-llama-bin-win-cuda-13.5-x64.zip`，兩個解壓到同一個資料夾。執行 `llama-server --version` 確認是 b12977。
2. 下載模型：`hf download SC117/Qwen4-35B-A3B-abliterated-UD-GGUF --include "UD-Q4_K_M/*" "mmproj-BF16.gguf" --local-dir .`
3. 啟動（`-m` 指第一個分片，第二個會自動載入；`-ot per_layer_token_embd=CPU` 把 PLE 表放到 CPU，Q4_K_M 才放得進 32 GB 顯存）：

```bat
llama-server -m UD-Q4_K_M\Qwen4-35B-A3B-abliterated-UD-Q4_K_M-00001-of-00002.gguf ^
  --mmproj mmproj-BF16.gguf -ot per_layer_token_embd=CPU --fit on ^
  -c 32768 -ctk q8_0 -ctv q8_0 --host 127.0.0.1 --port 8080
```

| 欄位 | 值 |
|---|---|
| Base URL | `http://127.0.0.1:8080/v1/chat/completions` |
| 模型 ID | 任意（llama-server 只載一個模型），例如 `qwen4` |
| 額外請求參數 JSON | `{"chat_template_kwargs": {"reasoning_effort": "off"}}`（關閉思考；要思考改 `"high"`，並把生成 Token 調到 12288 以上） |

「額外請求參數 JSON」只在「OpenAI 相容」類型出現，內容會合併進每次送出的請求，也可以用來傳 `top_k`、`min_p` 等 llama-server 支援的參數。

### 本地 GGUF（節點內建 llama.cpp）

1. 到 [llama.cpp Releases](https://github.com/ggml-org/llama.cpp/releases) 下載符合你顯卡的版本（NVIDIA 選 CUDA 版），解壓到任一資料夾。建議用 [v1.1.1](https://github.com/ggml-org/llama.cpp/releases/tag/v1.1.1) 以上；要跑 Qwen4 至少需要 b12971。
2. 在「本地 llama.cpp 與全域設定」的「llama-server 執行檔路徑」填入 `C:\llama.cpp\llama-server.exe`，或它所在的資料夾。
3. 按「🔍 檢查本地執行環境」，確認出現「✅ 將使用」。
4. 把 `.gguf` 模型放進 `ComfyUI/models/LLM/`（或在「模型根目錄」改成其他位置，模型放在其下的 `LLM/`），按「↻ 掃描 GGUF」後選擇模型與 mmproj。

「llama-server 額外啟動參數」會接在節點的固定參數後面；同名參數（例如 `-c`、`-ctk`、`-ngl`、`--fit`）以這裡為準，`-ot` 可以寫多次。模型、mmproj、host、port、api-key 由節點管理，不能覆寫。實際的完整啟動命令會印在終端機（`[T8 WebUI] 啟動 llama-server：…`）。

用內建路線跑 Qwen4-35B-A3B：llama-server 換成 [v1.1.1](https://github.com/ggml-org/llama.cpp/releases/tag/v1.1.1)，按「套用 Qwen4-35B-A3B 建議參數」（`-ot per_layer_token_embd=CPU --fit on`），在 API 來源選第一個分片 `…-00001-of-00002.gguf` 與 `mmproj-BF16.gguf`。「允許退回 llama-cpp-python」保持關閉，節點才會用這個 llama-server。

也可以在節點資料夾執行 `python install_local_qwen.py --runtime`，讓節點自行下載它驗證過的 llama-server，這樣就不用填路徑。

本地來源也可以設定推理強度、載入前顯存策略與影片取樣率，和節點的同名參數一致。

本地 GGUF 類型**不要填 Base URL 和模型 ID**，否則無法儲存。要用 LM Studio 這類已經在跑的服務，請選「OpenAI 相容」。

> [!NOTE]
> 本地 GGUF 一次只能載入一個模型，節點內建互斥鎖，多個分頁同時使用本地來源時會排隊。其他來源不受影響。

### Strata

連到已經在執行的 Strata 服務（預設 `http://127.0.0.1:8080`）。模型留空或填 `AUTO` 會用服務目前載入的模型。Strata 在本機時 API Key 選填；**在其他電腦上時要勾選「允許區網位址」，而且必須填 API Key**。

### 貞貞平價小屋 / 貞貞的 AI 工坊

填入對應的 API Key 即可。平價小屋的 Key 留空時，會讀取環境變數 `SEEDANCE_API_KEY`。

### 儲存檢查

儲存時會檢查類型與欄位是否相符：

| 會被拒絕 | 只會提醒 |
|---|---|
| 本地 GGUF 卻填了 Base URL / 模型 ID | 本地 GGUF 找不到選定的模型檔 |
| OpenAI 相容沒填 Base URL、網址不是 http(s)、沒填模型 ID | NVIDIA 網址但模型 ID 沒有 `/` |
| Strata 位址不是 http(s) | Strata 在區網但沒填 API Key |
| 平價小屋 / AI 工坊填了 Base URL | |

### Agent 靈魂（每個來源各自的人格 / 提示詞風格）

每個 API 來源都可以在「🧬 Agent 靈魂」寫一段人格設定（身份、本質、口吻、偏好題材、用詞習慣），也可以從 `.md` / `.txt` 載入。選用這個來源的分頁，送出的每次請求都會把它放在 system 訊息最前面，留空就不套用。Strata 來源一樣有效；本地 llama-cpp-python 路線不套用。

- 靈魂只影響**語氣、用詞與創作取向**；輸出格式、必要段落、輸出語言與長度仍以節點規則為準，所以像「收到任務只回一句『好』」這類聊天用的回應規則，不會出現在提示詞結果裡。
- 同一個模型可以存成多個來源，各配不同的靈魂（例如「寫實紀錄片」「古風仙俠」），在分頁上切換來源就是切換風格。
- 「👁 預覽完整請求」可以看到靈魂實際放進 system 訊息的位置。

### 設定檔

設定存在節點資料夾的 `.t8_webui.local.json`。勾選「把 API Key 存進設定檔」時，**Key 會以明文保存**；不勾選則每次啟動需重新輸入。請照上方「安裝」把它加進節點的 `.git/info/exclude`，避免不小心提交。**分享設定檔或回報問題前，請先清空 `api_key`。**

舊版的單一渠道設定會在啟動時自動轉成來源清單。

---

## 使用

### MiniMax H3

1. **左欄**點選 T8 模板，可用關鍵字搜尋或依「案例 / 社區 Skill」篩選。預設是「无（不使用 T8 案例）」，需要時再選。
2. **右欄**會顯示模板用途、結構錨點、推薦輸入與預覽 GIF。按「↙ 套用到提示詞」可帶入範例。
3. **中欄**選 API 來源、填寫提示詞、選擇生成類型、上傳首尾幀或參考圖（Ref2VA 最多 9 張，依序對應 `<Picture 1>`、`<Picture 2>`…）。
4. 按「運行提示詞優化」。

H3 分頁預設為 Ref2VA + English，需要時再切換。

「進階設定」裡的目標長度 0 = 自動，節點 1.40.2 起沒有上限。

「Prompt Relay 編排」把輸出模式切到 Prompt Relay 後，會另外輸出 global_prompt、local_prompts、time_ranges、relay_length 與 relay_report（在輸出下方的「Relay 輸出」）。

定向創作 Skill 會自動列出節點的所有選項，例如 1.43 新增的「兔子-舞蹈 / Dance」。

「視覺風格與分鏡（實驗）」可選色彩風格、創作者風格與分鏡導演，對應節點的同名配置。它們和外掛 MD 規範可以同時使用；兩者衝突時，請在 MD 裡寫明以哪個為準。

預覽 GIF 來自節點的預覽資源。若顯示「找不到預覽 GIF」，請在 ComfyUI 的節點上用「管理 / 更新 T8 動態預覽」下載一次，不影響生成。

### tela 長片分段（`||`）

給 tela 長影片用的輸出方式（依 tela v0.5.20 的 `tasks/minimax-h3/long-video.md`），不是另一個介面：H3 照平常設定（範本、Skill、風格、MD 規範都照用），勾選「tela 長片分段（||）」並選 `--window-frames` 即可。

- **能單次生成就不分段**：≤ 651 f（27.1 秒，`--spark on`）且顯存放得下時，官方建議單次生成，不要勾。目標時長不超過一窗時，勾了也只會單次生成。
- **窗長**：124 / 141（官方範例）、294 / 362（12–15 秒，不是官方範例值，顯存吃緊時改用 124 / 141）；重疊固定 22。總幀數依 tela 規則往上補到 `17k+5`（24 fps），窗數 = `1 + ceil((總幀數 − 窗長) / 步距)`，段數 = 窗數。已對照官方實例（124 窗：209 f = 2 窗、243 f = 3 窗、362 f = 4 窗；141 窗：243 f = 2 窗、277 f = 3 窗）。
- **每段都是完整提示詞**：從 `[Shot 1]` 開始、段內時間從 0 算、不寫窗號或 `@15-30s` 這類標記；第一段的 `subject_definitions:` 一字不改套到每一段；I2VA / FL2VA / L2VA 的對齊說明行只留在第一段；對白每秒約 2–3 字、同一句不跨段；每段開頭接上一段結尾的狀態。
- **tela 命令**：`--frames <總幀數> --window-frames <窗長> --window-overlap 22 --window-blend warmup:4:5`（講話或多步取樣器用 `pin`，有引導影片用 `average`），提示詞存成 UTF-8 TXT 用 `--prompt @檔案`。分窗時不能用 `--cfg > 1.0`、`--keyframe-until > 0`、`--controlnet`。第一次跑新長度時，以 tela 日誌報的窗數為準。

需要硬切換場景時不要用 `||`（窗的重疊會把硬切融成過場），請改用 tela 的 `--shots`，要硬切的鏡頭寫 `"chain": false`。

### H3 Image

1. 選 API 來源，填寫創作或編輯需求。
2. 選任務：「文生圖」不放參考圖；「圖像編輯」至少放 1 張，最多 16 張，依序為 `<Picture 1>`…
3. 選畫幅比例。文生圖只能用官方比例；圖像編輯可在「進階設定」填任意 `W:H`。
4. 「進階設定」也可以填寬、高，兩者都大於 0 時會換算比例並覆蓋上面的設定（文生圖取最接近的官方比例）。
5. 需要畫面上出現確切文字時，填在「逐字鎖定畫面文案」。

### MOSS Image

選處理方式（生成 / 僅校驗編譯）、輸出格式（Caption 自然描述 / Layout 空間排版）、寬高（8 的倍數）與描述語言。參考圖只給 LLM 參考，不是 MOSS 原生的圖像編輯。

### 外掛 MD 規範

把風格規範寫成 `.md` 放進節點資料夾的 `h3_rules/`（首次啟動會自動建立），或在介面上傳。H3 分頁的「規範 MD」區塊可勾選套用，也可多份疊加。

| 送進哪裡 | 行為 |
|---|---|
| **模板層**（預設，建議） | 比照 T8 模板放進 system 訊息：綁定你的提示詞為 `INSTANCE_INTENT`，自動抽出程式碼區塊裡的句子作為照抄句、`[场景]` `[光源]` 這類方括號作為待填欄位，並附自我檢查指示 |
| 硬性要求 | 原文貼進「硬性要求」，優先權最高 |
| 參考模板 | 原文貼進「參考模板」，只借鏡頭組織與風格，並自動切到「参考模板融合」模式 |

MD 的寫法建議：要照抄的句子放在程式碼區塊（三個反引號）裡，需要依場景替換的部分用 `[方括號]` 標示。

### 預覽完整請求

每個分頁的「送進 LLM 的完整內容」區塊：

- **👁 預覽完整請求**：在節點準備送出的那一刻攔截，不送出、不耗 token（Strata 也一樣）。
- **生成後**：自動顯示實際送出的內容；若觸發質量糾正，第二次請求也會列出。

圖片的 base64 資料會顯示為 `[圖片 N]`。

---

## 更新

```bash
cd comfyui-minimax-h3-prompt-enhancer-T8
git pull
```

重新啟動 `t8_webui.py` 即可，本專案的檔案不會被覆蓋。

啟動時若終端機出現 `[相容]` 開頭的訊息，表示節點更新後有常數改名或參數變更，介面已改用預設值頂替，大多數功能仍可使用。若節點新增了整個新節點（例如 1.41 的 H3 Image），或把核心函式改名、新增必填參數，則需要更新本專案。

---

## 常見問題

<details>
<summary><b>從本地來源切回 API 後，實際還是跑本地模型</b></summary>

通常是那組來源的類型仍是「本地 GGUF」，只是填了 API 網址。到「⚙ API 來源」把類型改成「OpenAI 相容」再儲存即可。新版會在清單上標示「⚠ 設定不一致」，分頁上也會顯示實際類型。
</details>

<details>
<summary><b>本地 GGUF 出現 <code>Failed to load shared library ... llama.dll</code></b></summary>

這是系統 Python 裡的 `llama-cpp-python` 缺少原生函式庫。請在設定頁填入 `llama-server.exe` 路徑，並保持「允許退回 llama-cpp-python」關閉。按「🔍 檢查本地執行環境」可以看到節點實際會使用哪個執行檔。
</details>

<details>
<summary><b>本地 GGUF 顯示「沒有可用的本地執行環境」</b></summary>

`llama-server` 路徑未填或填錯。路徑可以是 `llama-server.exe` 本身，也可以是它所在的資料夾。
</details>

<details>
<summary><b>啟動時出現 <code>ModuleNotFoundError</code> 或找不到節點</b></summary>

`t8_webui.py` 與 `t8_boot.py` 必須放在 T8 節點資料夾內，與 `nodes.py` 同一層。
</details>

<details>
<summary><b>H3 Image 或 MOSS Image 分頁沒有出現</b></summary>

節點版本太舊。H3 Image 需要 1.41 以上，MOSS Image 需要 1.36 以上，請 `git pull` 更新節點。
</details>

<details>
<summary><b>終端機出現 <code>StarletteDeprecationWarning: 'HTTP_422_UNPROCESSABLE_ENTITY' is deprecated</code></b></summary>

Gradio 與新版 Starlette 之間的棄用警告，不影響使用，可以忽略。
</details>

<details>
<summary><b>Gradio 版本較舊時介面出錯</b></summary>

請升級：`python -m pip install -U gradio`。本專案已相容 Gradio 4 到 6 的主要 API 差異，但以 6.x 測試最完整。
</details>

---

## 已知限制

- **需要其他 ComfyUI 節點輸入的參數不提供**：H3 的語音參考、角色表演聖經、表演導演、戰鬥鏡頭、空間標記使用節點預設（關閉）。
- **不支援上傳影片檔**：節點需要 ComfyUI 的影片物件。H3 的參考影片只能在 OpenAI 相容來源填寫公開 URL。
- **未包含 Seedance 2.0 分頁**。
- **共用設定**：所有連線到同一個 WebUI 的人共用同一份來源設定與 API Key，請勿在不信任的網路上使用 `--host 0.0.0.0`。
- **生成品質取決於模型**：T8 節點的規則對大模型最有效，小模型（例如 12B）可能無法完整遵守所有模板錨點與規範。

---

## 發布新版本（維護者）

推送 `v` 開頭的標籤，GitHub Actions 會自動檢查語法、打包並發布到 Releases：

```bash
git tag v2026.12.12
git push origin v2026.12.12
```

也可以在 Actions 頁選「Release」→「Run workflow」，手動填入標籤。

## 檔案說明

| 檔案 | 說明 |
|---|---|
| `t8_webui.py` | WebUI 主程式：介面、API 來源、並行、請求攔截、MD 規範 |
| `t8_boot.py` | 啟動層：提供 ComfyUI 模組替身，以套件方式載入節點模組（不執行節點的 `__init__.py`，不註冊 ComfyUI 節點） |
| `start_t8_webui.bat` | Windows 雙擊啟動 |
| `requirements-webui.txt` | Python 依賴（取這個名字是為了不和節點日後可能新增的 `requirements.txt` 衝突） |
| `.gitignore` | 只給本 repo 用，**不要**複製到節點資料夾 |

---

## 致謝

- [T8mars/comfyui-minimax-h3-prompt-enhancer-T8](https://github.com/T8mars/comfyui-minimax-h3-prompt-enhancer-T8)：所有提示詞規則、模板庫與官方 Skill 適配皆來自此節點。
- [Gradio](https://github.com/gradio-app/gradio)
- [llama.cpp](https://github.com/ggml-org/llama.cpp)
