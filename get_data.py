"""
get_data.py - downloads the two REAL, openly licensed datasets. No registration / permission request needed.

  python get_data.py soybean     # Khaki Corn-Belt soybean data (the paper's source), MIT licence, ~157 MB
  python get_data.py india       # official district-wise crop area/production/yield (APY), open licence
  python get_data.py all
  python get_data.py india --file path\\to\\crop-wise-area-production-yield.csv    # if the portal blocks scripts: download in browser, then this

SOYBEAN  : https://huggingface.co/datasets/notadib/usa-corn-belt-crop-yield  (file khaki_multi_crop_yield.csv)
INDIA    : India Data Portal "Crop Wise Area Production Yield" (Ministry of Agriculture & Farmers Welfare, ODC-By)
           https://ckandev.indiadataportal.com/dataset/area-production-yield-apy
If a download fails, the script prints the page to open; download the CSV by hand and save it to the path shown.
"""
import io, os, sys
import requests

SOY_URL = "https://huggingface.co/datasets/notadib/usa-corn-belt-crop-yield/resolve/main/khaki_multi_crop_yield.csv"
SOY_DEST = "data/soybean/khaki_multi_crop_yield.csv"
INDIA_DEST = "data/india/crop_production.csv"
# CKAN resource ids on the India Data Portal (newest first)
INDIA_RESOURCES = ["f980409d-49a2-42ae-9eb0-182365005c04",   # 1997-2023
                   "ead44f5f-6471-48ec-a488-4b5894302aaa"]   # 1997-2021
INDIA_HOSTS = ["https://indiadataportal.com", "https://ckandev.indiadataportal.com"]
STATES = ["Punjab", "Haryana"]


def download(url, dest):
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    with requests.get(url, stream=True, timeout=300, headers={"User-Agent": "Mozilla/5.0"}) as r:
        r.raise_for_status()
        with open(dest, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
    print(f"saved {dest}  ({os.path.getsize(dest) / 1e6:.1f} MB)")


def get_soybean():
    try:
        try:                                              # preferred: huggingface_hub (resumable, cached)
            from huggingface_hub import hf_hub_download
            p = hf_hub_download("notadib/usa-corn-belt-crop-yield", "khaki_multi_crop_yield.csv", repo_type="dataset")
            os.makedirs(os.path.dirname(SOY_DEST), exist_ok=True)
            import shutil; shutil.copy(p, SOY_DEST); print("saved", SOY_DEST)
        except ImportError:
            download(SOY_URL, SOY_DEST)
    except Exception as e:  # noqa
        print(f"Soybean download failed ({e}).\nOpen https://huggingface.co/datasets/notadib/usa-corn-belt-crop-yield/tree/main "
              f"-> khaki_multi_crop_yield.csv -> download, and save as {SOY_DEST}")


BROWSER = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/120 Safari/537.36",
           "Accept": "text/csv,*/*"}
INDIA_DIRECT = ["https://ckandev.indiadataportal.com/dataset/80789131-1b7d-4809-a03e-7ce88cee2917/resource/"
                "ead44f5f-6471-48ec-a488-4b5894302aaa/download/crop-wise-area-production-yield.csv"]
INDIA_PAGE = "https://ckandev.indiadataportal.com/dataset/area-production-yield-apy/resource/ead44f5f-6471-48ec-a488-4b5894302aaa"


def _save_india_csv(path_or_bytes):
    """Validate that it is a real CSV, keep Punjab/Haryana rows, write data/india/crop_production.csv."""
    import pandas as pd
    src = io.BytesIO(path_or_bytes) if isinstance(path_or_bytes, bytes) else path_or_bytes
    df = pd.read_csv(src, low_memory=False)
    sc = next((c for c in df.columns if str(c).lower() in ("state_name", "state")), None)
    if sc is None:
        raise ValueError(f"not the APY file (columns: {list(df.columns)[:8]})")
    df = df[df[sc].astype(str).str.strip().str.title().isin(STATES)]
    if len(df) == 0:
        raise ValueError("no Punjab/Haryana rows found")
    os.makedirs(os.path.dirname(INDIA_DEST), exist_ok=True)
    df.to_csv(INDIA_DEST, index=False)
    print(f"saved {INDIA_DEST}: {len(df)} Punjab/Haryana rows; columns = {list(df.columns)}")


def get_india(file=None):
    if file:                                       # a CSV you downloaded by hand in your browser
        _save_india_csv(file)
        return
    urls = INDIA_DIRECT + [f"{h}/datastore/dump/{r}?format=csv" for h in INDIA_HOSTS for r in INDIA_RESOURCES]
    for url in urls:
        try:
            print("trying", url)
            r = requests.get(url, timeout=600, headers=BROWSER)
            r.raise_for_status()
            if r.content[:200].lstrip().lower().startswith((b"<!doctype", b"<html")):
                raise ValueError("server returned a web page, not a CSV")
            _save_india_csv(r.content)
            return
        except Exception as e:  # noqa
            print("  failed:", str(e)[:150])
    print(f"""
Automatic download is blocked by the portal. Do this by hand in your browser (1 minute):
  1. open  {INDIA_PAGE}
  2. click 'Download' -> 'CSV'   (file name: crop-wise-area-production-yield.csv, whole India, ~60 MB)
  3. then run:   python get_data.py india --file "C:\\path\\to\\crop-wise-area-production-yield.csv"
     (this keeps only Punjab + Haryana and saves data/india/crop_production.csv)""")


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    fpath = sys.argv[sys.argv.index("--file") + 1] if "--file" in sys.argv else None
    if what in ("soybean", "all"):
        get_soybean()
    if what in ("india", "all"):
        get_india(fpath)
