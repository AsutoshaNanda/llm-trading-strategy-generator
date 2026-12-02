# Final summary: LLM Trading Strategy Generator

This file explains the whole project in plain English: what it does, how it works, what I tried, and what the results are. The facts come from the notebook, the README and the commit history in this repo.

## 1. Summary

- **What it does:** I give 1 example trading function. A language model writes 5 new trading functions in the same style. The app runs the chosen function on real stock prices and shows the trades.
- **Models:** 3 paid frontier models (GPT-4o, Claude Sonnet 4.5, Gemini 2.5 Pro) and 2 open models (CodeQwen 1.5 7B, CodeGemma 7B).
- **Data:** 60 days of closing prices for 46 tickers from Yahoo Finance (43 downloaded; 3 are delisted).
- **App:** A Gradio page: pick a model, generate code, view 1 strategy, run it.
- **Important:** The app shows trade decisions only. It does not measure profit. It is not investment advice.

## 2. Final algorithm and model

- **Code generation:** A system prompt fixes the rules: same function shape, use `Trade(ticker, quantity)`, return a list of trades, and use thresholds that trigger on real data.
- **Strategy types the models write:** Momentum, mean reversion, moving-average crossover, RSI, volatility breakout, and random.
- **Run:** The code splits the model output into `trade1` to `trade6`, then runs the chosen function with Python `exec` and the price data.

## 3. Inputs and outputs

| | What it is |
|---|---|
| **Input** | An example trading function, a model choice, and a strategy number (2 to 6). |
| **Output 1** | The code of 5 new trading functions. |
| **Output 2** | The trades from 1 function, for example `Trade(AAPL, 100)` (buy) or `Trade(TSLA, -50)` (sell). |

## 4. Libraries and frameworks

- Python, OpenAI SDK, Anthropic SDK, Google Gemini SDK
- Hugging Face Transformers and PyTorch (open models on Apple MPS)
- yfinance (prices), pandas, NumPy, Matplotlib
- Gradio (web page)

## 5. Pipeline

1. Download 60 days of prices for each ticker. Skip tickers with no data.
2. Send the system prompt and the example function to the chosen model. Stream the answer.
3. Clean the code (remove Markdown fences and known bad lines).
4. Split the code into separate trade functions.
5. Run the chosen function with the prices. If it returns no trades, ask the model again (up to 10 tries).
6. Show the code and the trades.

## 6. What I tried

| What I tried | Result | What it taught me |
|---|---|---|
| GPT strategies | Often changed and often gave empty trade lists | Add checks and retries. |
| Gemini strategies | Trade 3 had a code error | Clean the code before I run it. |
| A separate prompt for OpenAI models | GPT got its own system and user prompts | The same prompt does not suit every model. |
| Open models (CodeQwen, CodeGemma) on my Mac | They run locally | Small open models can write code, with more errors. |
| A profit test (backtest) | Not done | The next step is to measure profit and loss. |

## 7. Problems and fixes

| Problem | Fix |
|---|---|
| Generated code gave no trades (thresholds too strict). | Ask for thresholds that trigger often, add a fallback, and retry up to 10 times. |
| Generated code had syntax errors. | A `sanitize_generated_code` step removes bad lines before the run. |
| 3 tickers (SPLK, TWTR, FEYE) had no data. | Skip a ticker when the download is empty. |
| Running model code with `exec` can be unsafe. | Not fixed. Run it in a sandbox in a real product. |

## 8. My own contribution

All code commits in this repo are mine. 4 commits came from the GitHub Copilot agent: they added documentation and a workflow that I later deleted.

## 9. Impact and results

| Result | Value | Source |
|---|---|---|
| Tickers with data | 43 of 46 | [Trading Project.ipynb](Trading%20Project.ipynb) output |
| Profit or loss of any strategy | Not measured | - |

## 10. Lessons learned

- Language models write different code each time. Validate the code, then retry.
- Always clean generated code before you run it.
- A trading idea needs a backtest (a test on past prices) before anyone trusts it.
- Never run untrusted code without a sandbox.
