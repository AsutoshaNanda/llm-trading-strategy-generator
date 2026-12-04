# Final summary: LLM Trading Strategy Generator

This file explains the whole project in plain English: what it does, how it works, what I tried, and what the results are. The facts come from the notebook, the README and the commit history in this repo.

## 1. Summary

- **What it does:** I give 1 example trading function. A language model writes 5 new trading functions in the same style. The app runs the chosen function on real stock prices and shows the trades.
- **Models:** 3 paid frontier models (GPT-4o, Claude Sonnet 4.5, Gemini 2.5 Pro) and 2 open models (CodeQwen 1.5 7B, CodeGemma 7B).
- **Data:** 60 days of prices for 46 tickers from Yahoo Finance (43 downloaded; 3 are delisted).
- **App:** A Gradio page: pick a model, generate code, view 1 strategy, run it.
- **Important:** The app shows trade decisions only. It does not measure profit. It is not investment advice.

## Words used in this file

| Word | Meaning |
|---|---|
| **Trading strategy** | A rule that decides which stock to buy or sell, and how many shares. |
| **Ticker** | The short code of a stock, for example AAPL for Apple. |
| **`Trade(ticker, quantity)`** | 1 decision. A positive quantity means buy. A negative quantity means sell. |
| **Momentum, mean reversion, RSI** | Common strategy types: follow the trend, bet on a return to the average, or use a measure of how fast the price moved. |
| **Backtest** | A test of a strategy on past prices to measure its profit or loss. |
| **`exec`** | A Python command that runs code from a text string. |

## 2. Final algorithm and model

- **Code generation:** A system prompt fixes the rules: same function shape, use `Trade(ticker, quantity)`, return a list of trades, and use limits that trigger on real data (trades for at least 5% to 15% of the tickers).
- **Strategy types that the models write:** Momentum, mean reversion, moving-average crossover, RSI, volatility breakout, and random.
- **Run:** The code splits the model output into `trade1` to `trade6`, then runs the chosen function with `exec` and the price data.

## 3. Inputs and outputs

| | What it is |
|---|---|
| **Input** | An example trading function, a model choice, and a strategy number (2 to 6). |
| **Output 1** | The code of 5 new trading functions. |
| **Output 2** | The trades from 1 function, for example `Trade(AAPL, 100)` (buy) or `Trade(TSLA, -50)` (sell). |

**1 real example: how a function picks a trade.** This is my example function from the notebook:

```python
def trade1():
    # Buy top performing stock in the last 5 days
    avg_prices = {ticker: np.mean(prices[ticker][:5]) for ticker in tickers}
    best_ticker = max(avg_prices, key=avg_prices.get)
    return [Trade(best_ticker, 100)]
```

- **State it reads:** The price list of each ticker.
- **Action list:** 1 trade, `Trade(any ticker, any quantity)`.
- **Choice:** Take the average of the first 5 prices of each ticker, and buy 100 shares of the ticker with the highest average.
- **Error found later:** The comment says "top performing", but the code picks the stock with the highest price, not the biggest rise. The first 5 prices are probably the oldest 5 days, not the last 5. The models copy this style, so they can copy this error.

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

## 6. How I checked the output

- **Code check:** The code must run with no error and must return at least 1 trade. If not, the app asks the model again (up to 10 tries).
- **Data check:** Tickers with no price data are skipped (3 of 46).
- **Not done:** No backtest. So the profit or loss of every strategy is unknown, and no strategy can be called good.
- **Error analysis:** GPT strategies often gave empty trade lists. Gemini's trade 3 had a code error. The example function has the logic error in section 3.

## 7. What I tried

| What I tried | What it is | Result | What I learned |
|---|---|---|---|
| GPT strategies | GPT-4o writes 5 functions | Often changed and often gave empty trade lists | Add checks and retries. |
| Gemini strategies | Gemini 2.5 Pro writes 5 functions | Trade 3 had a code error | Clean the code before I run it. |
| A separate prompt for OpenAI models | Own system and user prompts for GPT | GPT got prompts that fit it | The same prompt does not suit every model. |
| Open models on my Mac | CodeQwen and CodeGemma, run locally | They run, with more errors | Small open models can write code, but less reliably. |

## 8. Problems and fixes

| Problem | Fix |
|---|---|
| Generated code gave no trades (limits too strict). | Ask for limits that trigger often, add a fallback, and retry up to 10 times. |
| Generated code had syntax errors. | A `sanitize_generated_code` step removes bad lines before the run. |
| 3 tickers (SPLK, TWTR, FEYE) had no data. | Skip a ticker when the download is empty. |
| Running model code with `exec` can be unsafe. | Not fixed. Run it in a sandbox in a real product. |

## 9. How to repeat the result

| Item | What the repo has |
|---|---|
| Data | Downloaded live with `period='60d'`, so each run uses different days. The prices are not saved. |
| Models | No temperature and no seed are set, so each run gives different code. |
| Library versions | Not fixed. There is no `requirements.txt` file. |
| Tests | No tests. |
| How to run | Put the API keys in a `.env` file and run [Trading Project.ipynb](Trading%20Project.ipynb). The open models need an Apple Mac (MPS). |

## 10. Impact and results

| Result | Value | Source |
|---|---|---|
| Tickers with data | 43 of 46 | [Trading Project.ipynb](Trading%20Project.ipynb) output |
| Models in the app | 5 (3 paid, 2 open) | Same notebook |

## 11. Lessons learned

- Language models write different code each time. Check the code, then retry.
- Always clean generated code before you run it.
- A trading idea needs a backtest before anyone trusts it.
- Check that the example code does what its comment says. The model copies its mistakes.
- Never run untrusted code without a sandbox.
