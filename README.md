App.py ---------------------------------------
"""Local web server: serves the page and handles POST /analyze. Run: python app.py"""
import os
import base64, json, os, traceback
from http.server import BaseHTTPRequestHandler, HTTPServer
import config, excel_reader, data_processor, prompt_builder, model_client

HERE = os.path.dirname(os.path.abspath(__file__))
STATIC = {"/": ("index.html", "text/html"), "/style.css": ("style.css", "text/css"),
          "/script.js": ("script.js", "application/javascript")}

class Handler(BaseHTTPRequestHandler):
    def reply(self, code, payload, ctype="application/json"):
        """Sends a response. payload: dict (JSON) or bytes."""
        data = json.dumps(payload).encode() if isinstance(payload, dict) else payload
        self.send_response(code)
        self.send_header("Content-Type", ctype + "; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        """Serves only the three whitelisted static files."""
        if self.path in STATIC:
            name, ctype = STATIC[self.path]
            with open(os.path.join(HERE, name), "rb") as f:
                return self.reply(200, f.read(), ctype)
        self.reply(404, {"error": "Not found"})

    def do_POST(self):
        """Pipeline: save file -> read -> analyse -> prompt -> LLM -> JSON reply."""
        if self.path != "/analyze":
            return self.reply(404, {"error": "Not found"})
        try:
            length = int(self.headers.get("Content-Length", 0))
            if length > config.MAX_UPLOAD_MB * 1024 * 1024 * 2:
                raise ValueError("File too large.")
            req = json.loads(self.rfile.read(length))
            name = excel_reader.safe_filename(req.get("filename", ""))
            reference = req.get("reference", "").strip()
            if not reference:
                raise ValueError("Reference instructions are required.")
            filename = os.path.basename(filename)

            path = os.path.join(HERE, "uploads", name)

            with open(path, "wb") as f:
                f.write(file_data)
            # path = os.path.join(HERE, "uploads", name)
            # with open(path, "wb") as f:
            #     f.write(base64.b64decode(req["file_b64"]))
            df = excel_reader.read_data_file(path)
            if df.empty:
                raise ValueError("The file contains no data rows.")
            results = data_processor.analyse(df, reference)
            report = prompt_builder.python_report(results)
            if req.get("preview_only"):  # validation step: no LLM call
                return self.reply(200, {"rows": len(df), "cols": len(df.columns)})
            system, user = prompt_builder.build_prompt(reference, results)
            self.reply(200, {"python_report": report, "llm_analysis": model_client.ask_model(system, user)})
        except (ValueError, RuntimeError) as err:
            self.reply(400, {"error": str(err)})
        except Exception:
            traceback.print_exc()
            self.reply(500, {"error": "Unexpected server error; see the Command Prompt window."})

if __name__ == "__main__":
    print(f"Open http://{config.HOST}:{config.PORT}")
    HTTPServer((config.HOST, config.PORT), Handler).serve_forever()



Config.py--------------------------------------------------------------------
"""Central settings. Edit here; no other file needs changing."""
HOST = "127.0.0.1"          # localhost only: data never leaves this machine
PORT = 8000
LM_STUDIO_URL = "http://localhost:1234/v1/chat/completions" """LM_STUDIO_URL = "http://<LM Studio PC IP>:1234/v1/chat/completions"""
MODEL_NAME = "local-model"  # paste the identifier shown in LM Studio
TEMPERATURE = 0.2           # low = more factual, less creative
MAX_OUTPUT_TOKENS = 1500
REQUEST_TIMEOUT = 300       # seconds; local models can be slow
MAX_SAMPLE_ROWS = 30        # evenly spaced rows sent to the model
MAX_EXCEEDANCE_ROWS = 25    # out-of-range rows listed in the prompt
MAX_UPLOAD_MB = 50
ALLOWED_EXTENSIONS = (".xlsx", ".csv")  # .csv = offline fallback


Dataprocessor.py-----------------------------------------------------------------
"""All numbers are calculated here with Pandas, never by the LLM."""
import re
import pandas as pd
import config

def find_timestamp_column(df):
    """Returns the name of the first column that looks like a timestamp, or None."""
    for col in df.columns:
        if "time" in str(col).lower() or "date" in str(col).lower():
            return col
    return None

def split_columns(df, ts_col):
    """Finds numeric columns (text numbers are converted on a COPY; original untouched).
    Returns: (numeric DataFrame, dict of invalid-value counts per column)."""
    numeric, invalid = {}, {}
    for col in df.columns:
        if col == ts_col:
            continue
        converted = pd.to_numeric(df[col], errors="coerce")
        had_value = df[col].notna()
        # Treat as sensor column if most non-empty cells are numbers
        if had_value.sum() and converted[had_value].notna().mean() >= 0.8:
            numeric[col] = converted
            invalid[col] = int((had_value & converted.isna()).sum())
    return pd.DataFrame(numeric), invalid

def parse_limits(text, columns):
    """Reads lines like 'Temperature lower limit: 40' from the user's text.
    Returns: {column: {'lower': x, 'upper': y}}. Natural-language ranges are NOT guessed."""
    pattern = r"([A-Za-z_ ]+?)\s+(lower|upper)\s+limit\s*(?:\([^)]*\))?\s*:\s*(-?\d+(?:\.\d+)?)"
    limits = {}
    for name, kind, value in re.findall(pattern, text, flags=re.IGNORECASE):
        for col in columns:
            if str(col).lower() in name.strip().lower():
                limits.setdefault(col, {})[kind.lower()] = float(value)
    return limits

def analyse(df, reference_text):
    """Runs the full pipeline. Input: DataFrame, user's reference text.
    Returns: dict with metadata, stats, quality, limit results, samples."""
    ts_col = find_timestamp_column(df)
    nums, invalid = split_columns(df, ts_col)
    ts = df[ts_col].astype(str) if ts_col else pd.Series(df.index.astype(str), index=df.index)
    info = {"rows": len(df), "cols": len(df.columns), "ts_col": ts_col,
            "parameters": list(nums.columns), "duplicates": int(df.duplicated().sum()),
            "time_range": f"{ts.iloc[0]} to {ts.iloc[-1]}" if len(df) else "n/a"}
    stats = {}
    for col in nums.columns:
        s = nums[col]
        valid = s.dropna()
        if valid.empty:
            continue
        stats[col] = {"min": valid.min(), "max": valid.max(), "mean": valid.mean(),
                      "median": valid.median(), "std": valid.std(),
                      "valid": len(valid), "missing": int(df[col].isna().sum()),
                      "invalid": invalid[col], "t_min": ts[valid.idxmin()],
                      "t_max": ts[valid.idxmax()],
                      "change": valid.iloc[-1] - valid.iloc[0]}  # last minus first
    limits = parse_limits(reference_text, list(nums.columns))
    exceed = {}
    for col, lim in limits.items():
        s = nums[col]
        below = s < lim["lower"] if "lower" in lim else s != s  # all-False if no limit
        above = s > lim["upper"] if "upper" in lim else s != s
        out = below | above
        exceed[col] = {"limits": lim, "below": int(below.sum()), "above": int(above.sum()),
                       "percent": 100 * out.sum() / max(s.notna().sum(), 1),
                       "rows": [(ts[i], s[i], "below limit" if below[i] else "above limit")
                                for i in s.index[out]]}
    step = max(len(df) // config.MAX_SAMPLE_ROWS, 1)
    sample = pd.concat([ts.rename("Timestamp"), nums], axis=1).iloc[::step].head(config.MAX_SAMPLE_ROWS)
    return {"info": info, "stats": stats, "exceed": exceed, "sample": sample,
            "sample_step": step, "invalid": invalid}


Excel_Reader.py------------------------------------------------------------------
"""Reads an uploaded .xlsx (or .csv fallback) into a Pandas DataFrame."""
import os
import pandas as pd

def safe_filename(name):
    """Strip any path parts so uploads cannot escape the uploads folder.
    Input: raw filename. Returns: bare filename. Raises ValueError if type not allowed."""
    import config
    name = os.path.basename(name.replace("\\", "/"))
    if not name.lower().endswith(config.ALLOWED_EXTENSIONS):
        raise ValueError("Only .xlsx files (or .csv) are accepted.")
    return name

def read_data_file(path):
    """Load the file. Input: path. Returns: DataFrame with original values (nothing removed)."""
    try:
        if path.lower().endswith(".csv"):
            return pd.read_csv(path)
        return pd.read_excel(path)  # needs openpyxl; check: python -c "import openpyxl"
    except ImportError:
        raise ValueError("Excel reader (openpyxl) is not installed. Save the sheet as CSV and upload that.")
    except Exception as err:
        raise ValueError(f"File could not be read: {err}")

Index.html-------------------------------------------------------------------------------
<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Avionics Data Assistant</title><link rel="stylesheet" href="style.css"></head>
<body><main>
<h1>Avionics Data Assistant</h1>
<p class="note">Offline analytical aid for approved or synthetic data. Not for flight or safety decisions.</p>
<section><h2>1. Data file</h2>
<input type="file" id="file" accept=".xlsx,.csv"> <span id="fileInfo">No file selected</span></section>
<section><h2>2. Reference instructions</h2>
<textarea id="reference" rows="10" placeholder="Aircraft context, sensor definitions, units, questions.&#10;For exact range checks use one line per limit:&#10;Temperature lower limit: 40&#10;Temperature upper limit: 80"></textarea></section>
<section><button id="go">Generate analysis</button> <button id="reset" class="secondary">Clear</button>
<span id="status"></span></section>
<section id="out" hidden>
<h2>Calculated by Python</h2><pre id="pyOut"></pre>
<h2>Interpretation by the language model</h2><pre id="llmOut"></pre></section>
<p id="error" role="alert"></p>
</main><script src="script.js"></script></body></html>


Make_test_data.py---------------------------------------------------------------------------------
"""Creates synthetic test data. Run: python make_test_data.py"""
import pandas as pd
rows = 1000
t = pd.date_range("2026-01-01 10:00:00", periods=rows, freq="s").strftime("%H:%M:%S")
df = pd.DataFrame({"Timestamp": t,
                   "Temperature": [60 + (i % 20) for i in range(rows)],   # 60..79 normal
                   "Pressure": [100 + (i % 10) for i in range(rows)],
                   "Altitude": [1000 + 2 * i for i in range(rows)]})
df.loc[[100, 101, 102], "Temperature"] = [85, 90, 95]   # 3 above 80
df.loc[[500, 501], "Temperature"] = [35, 30]            # 2 below 40
df.loc[[200, 201, 202, 203], "Pressure"] = None         # 4 missing
import os
os.makedirs("uploads", exist_ok=True)
try:
    df.to_excel("uploads/test_data.xlsx", index=False); print("Wrote test_data.xlsx")
except ImportError:
    df.to_csv("uploads/test_data.csv", index=False); print("openpyxl missing: wrote CSV instead")


model_client.py-------------------------------------------------------------------------------------
"""Talks to LM Studio's local OpenAI-compatible server using only the standard library."""
import json, socket, urllib.request, urllib.error
import config

def ask_model(system, user):
    """Sends the prompt. Returns the model's text. Raises RuntimeError with a clear message."""
    body = json.dumps({"model": config.MODEL_NAME, "temperature": config.TEMPERATURE,
                       "max_tokens": config.MAX_OUTPUT_TOKENS,
                       "messages": [{"role": "system", "content": system},
                                    {"role": "user", "content": user}]}).encode("utf-8")
    req = urllib.request.Request(config.LM_STUDIO_URL, data=body,
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=config.REQUEST_TIMEOUT) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return data["choices"][0]["message"]["content"]
    except urllib.error.HTTPError as err:
        detail = err.read().decode("utf-8", "ignore")[:300]
        if "context" in detail.lower():
            raise RuntimeError("Prompt exceeds the model context window. Lower MAX_SAMPLE_ROWS in config.py.")
        if "model" in detail.lower():
            raise RuntimeError(f"Model not loaded or wrong MODEL_NAME. LM Studio said: {detail}")
        raise RuntimeError(f"LM Studio error {err.code}: {detail}")
    except (socket.timeout, TimeoutError):
        raise RuntimeError("The model timed out. Raise REQUEST_TIMEOUT or use a smaller model.")
    except urllib.error.URLError:
        raise RuntimeError("Cannot reach LM Studio. Start its local server (Developer tab) on port 1234.")
    except (KeyError, IndexError, ValueError):
        raise RuntimeError("LM Studio returned an unexpected response.")


prompt_builder.py-----------------------------------------------------------------------------
"""Talks to LM Studio's local OpenAI-compatible server using only the standard library."""
import json, socket, urllib.request, urllib.error
import config

def ask_model(system, user):
    """Sends the prompt. Returns the model's text. Raises RuntimeError with a clear message."""
    body = json.dumps({"model": config.MODEL_NAME, "temperature": config.TEMPERATURE,
                       "max_tokens": config.MAX_OUTPUT_TOKENS,
                       "messages": [{"role": "system", "content": system},
                                    {"role": "user", "content": user}]}).encode("utf-8")
    req = urllib.request.Request(config.LM_STUDIO_URL, data=body,
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=config.REQUEST_TIMEOUT) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return data["choices"][0]["message"]["content"]
    except urllib.error.HTTPError as err:
        detail = err.read().decode("utf-8", "ignore")[:300]
        if "context" in detail.lower():
            raise RuntimeError("Prompt exceeds the model context window. Lower MAX_SAMPLE_ROWS in config.py.")
        if "model" in detail.lower():
            raise RuntimeError(f"Model not loaded or wrong MODEL_NAME. LM Studio said: {detail}")
        raise RuntimeError(f"LM Studio error {err.code}: {detail}")
    except (socket.timeout, TimeoutError):
        raise RuntimeError("The model timed out. Raise REQUEST_TIMEOUT or use a smaller model.")
    except urllib.error.URLError:
        raise RuntimeError("Cannot reach LM Studio. Start its local server (Developer tab) on port 1234.")
    except (KeyError, IndexError, ValueError):
        raise RuntimeError("LM Studio returned an unexpected response.")


        
script.JS-------------------------------------------------------------------
// Frontend logic: reads the file, posts it with the instructions to the Python backend.
const $ = id => document.getElementById(id);

// Reads a File as base64 text so it can travel inside a JSON body.
function readBase64(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result.split(",")[1]);
    reader.onerror = () => reject(new Error("Could not read the file."));
    reader.readAsDataURL(file);
  });
}

// Sends data to the backend; throws an Error with the server's message on failure.
async function post(payload) {
  const res = await fetch("/analyze", {method: "POST", body: JSON.stringify(payload)});
  const data = await res.json();
  if (!res.ok) throw new Error(data.error);
  return data;
}

// Validates the file as soon as it is chosen and shows rows/columns.
$("file").addEventListener("change", async () => {
  const file = $("file").files[0];
  $("error").textContent = "";
  if (!file) return;
  if (!/\.(xlsx|csv)$/i.test(file.name)) {
    $("error").textContent = "Please choose an .xlsx file."; $("file").value = ""; return;
  }
  $("fileInfo").textContent = file.name + " - checking...";
  try {
    const d = await post({filename: file.name, file_b64: await readBase64(file),
                          reference: "check", preview_only: true});
    $("fileInfo").textContent = `${file.name}: ${d.rows} rows, ${d.cols} columns`;
  } catch (e) { $("fileInfo").textContent = file.name; $("error").textContent = e.message; }
});

$("go").addEventListener("click", async () => {
  const file = $("file").files[0], reference = $("reference").value.trim();
  $("error").textContent = "";
  if (!file || !reference) { $("error").textContent = "Select a file and enter reference instructions."; return; }
  $("go").disabled = true; $("status").textContent = "Analysing... local models can take minutes.";
  try {
    const d = await post({filename: file.name, file_b64: await readBase64(file), reference});
    $("pyOut").textContent = d.python_report; $("llmOut").textContent = d.llm_analysis;
    $("out").hidden = false;
  } catch (e) { $("error").textContent = e.message; }
  $("go").disabled = false; $("status").textContent = "";
});

$("reset").addEventListener("click", () => {
  $("file").value = ""; $("reference").value = ""; $("fileInfo").textContent = "No file selected";
  $("out").hidden = true; $("error").textContent = "";
});



style.css-------------------------------------------------------------------------
body{font:16px/1.5 Georgia,serif;background:#f3f4f2;color:#1d252c;margin:0}
main{max-width:860px;margin:0 auto;padding:24px 16px}
h1{font-size:1.7rem;margin:0}h2{font-size:1.05rem;margin:0 0 6px}
section{background:#fff;border:1px solid #c9cfd3;padding:14px;margin-top:14px}
.note{color:#4a5560;margin-top:2px}
textarea{width:100%;box-sizing:border-box;font:14px Consolas,monospace;padding:8px}
button{background:#1f4e6e;color:#fff;border:0;padding:9px 18px;font-size:1rem;cursor:pointer}
button.secondary{background:#6b7780}button:disabled{opacity:.5;cursor:wait}
button:focus-visible,input:focus-visible,textarea:focus-visible{outline:3px solid #e0a100}
pre{white-space:pre-wrap;font:14px/1.45 Consolas,monospace;margin:0 0 14px;overflow-x:auto}
#error{color:#9b1c1c;font-weight:bold}




