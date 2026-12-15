# smallest test: is there a GPU, how much memory, does the internet work
import subprocess, torch, urllib.request, json, shutil, os
info = {"cuda": torch.cuda.is_available(),
        "gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
        "gpu_mem_gb": [round(torch.cuda.get_device_properties(i).total_memory / 1e9, 1) for i in range(torch.cuda.device_count())],
        "ram_gb": round(os.sysconf('SC_PAGE_SIZE') * os.sysconf('SC_PHYS_PAGES') / 1e9, 1),
        "disk_free_gb": round(shutil.disk_usage('/kaggle/working').free / 1e9, 1),
        "torch": torch.__version__}
try:
    urllib.request.urlopen("https://huggingface.co", timeout=20); info["internet"] = True
except Exception as e:
    info["internet"] = str(e)[:100]
print(json.dumps(info)); json.dump(info, open("/kaggle/working/hello.json", "w"))
