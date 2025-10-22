from huggingface_hub import HfApi
api = HfApi()

api.upload_large_folder(
    repo_id="lsmpp/qwenillustrious",
    repo_type="model",
    folder_path=".",
)