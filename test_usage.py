# import torch
# from diffusers import FluxKontextPipeline, FluxTransformer2DModel, TorchAoConfig
# from diffusers.utils import load_image

# dtype = torch.bfloat16
# quantization_config = TorchAoConfig("float8wo_e4m3")
# model_id = "models/FLUX.1-Kontext-dev"

# transformer = FluxTransformer2DModel.from_pretrained(
#     model_id,
#     subfolder="transformer",
#     quantization_config=quantization_config,
#     torch_dtype=dtype,
# )
# pipe = FluxKontextPipeline.from_pretrained(model_id, transformer=transformer, torch_dtype=torch.bfloat16)
# pipe.to("cuda")
# pipe.enable_model_cpu_offload()


# input_image = load_image("https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/diffusers/cat.png")

# image = pipe(
#   image=input_image,
#   prompt="Add a hat to the cat",
#   guidance_scale=2.5
# ).images[0]

# image.save("output.png")


# Requires transformers>=4.51.0
# Requires sentence-transformers>=2.7.0

from sentence_transformers import SentenceTransformer

# Load the model
model = SentenceTransformer("models/Qwen3-Embedding-0.6B")

# We recommend enabling flash_attention_2 for better acceleration and memory saving,
# together with setting `padding_side` to "left":
# model = SentenceTransformer(
#     "Qwen/Qwen3-Embedding-0.6B",
#     model_kwargs={"attn_implementation": "flash_attention_2", "device_map": "auto"},
#     tokenizer_kwargs={"padding_side": "left"},
# )

# The queries and documents to embed
queries = [
    "What is the capital of China?",
    "Explain gravity",
]
documents = [
    "The capital of China is Beijing.",
    "Gravity is a force that attracts two bodies towards each other. It gives weight to physical objects and is responsible for the movement of planets around the sun.",
]

# Encode the queries and documents. Note that queries benefit from using a prompt
# Here we use the prompt called "query" stored under `model.prompts`, but you can
# also pass your own prompt via the `prompt` argument
query_embeddings = model.encode(queries, prompt_name="query")
document_embeddings = model.encode(documents)

# Compute the (cosine) similarity between the query and document embeddings
similarity = model.similarity(query_embeddings, document_embeddings)
print(similarity)
# tensor([[0.7646, 0.1414],
#         [0.1355, 0.6000]])

# import torch
# from diffusers import StableDiffusionXLPipeline

# model_id = "models/waiNSFWIllustrious_v140.safetensors"
# pipe = StableDiffusionXLPipeline.from_single_file(
#     model_id,
#     torch_dtype=torch.float16,
#     use_safetensors=True,
# )
# pipe.to("cuda")
# image = pipe(prompt="A fantasy landscape, trending on artstation", negative_prompt="nsfw", num_inference_steps=35).images[0]
# image.save("output.png")

