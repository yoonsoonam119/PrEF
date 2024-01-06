import requests
import torch
import wget
import zipfile
import os

def download_weights():
    url = (
        "https://drive.google.com/file/d/17AQtGQJMkizksxFqFdbB1kdqq5m19zKG/view?usp=drive_link"
    )

    local_filename = url.split('/')[-1]
    # NOTE the stream=True parameter below
    with requests.get(url, stream=True) as r:
        r.raise_for_status()
        with open(local_filename, 'wb') as f:
            for chunk in r.iter_content(chunk_size=8192):
                # If you have chunk encoded response uncomment if
                # and set chunk_size parameter to None.
                # if chunk:
                f.write(chunk)
    return local_filename
    filename = wget.download(url)
    # Streaming, so we can iterate over the response.
    path_to_zip_file = os.path.join(os.getcwd(), filename)
    directory_to_extract_to = os.path.join(os.getcwd(), "cifar10_models")
    with zipfile.ZipFile(path_to_zip_file, "r") as zip_ref:
        zip_ref.extractall(directory_to_extract_to)
        print("Unzip file successful!")

    print("Download successful.")
    return torch.load('resnet_trained.data')['model']