import sys
from pathlib import Path

from huggingface_hub import hf_hub_download  # pyright: ignore[reportMissingImports]
from tqdm.auto import tqdm


class DownloadTqdm(tqdm):
    def display(self, msg=None, pos=None):
        if self.unit == "B" and not self.desc.endswith(": downloading bytes"):
            rate = self.format_dict.get("rate") or 0
            print(f"HF_PROGRESS {int(self.n)} {int(self.total or 0)} {rate:.3f}", flush=True)


if __name__ == "__main__":
    repository, filename, local_directory = sys.argv[1:]
    result = hf_hub_download(
        repository, filename, local_dir=local_directory, tqdm_class=DownloadTqdm
    )
    size = Path(result).stat().st_size
    print(f"HF_PROGRESS {size} {size} 0", flush=True)
