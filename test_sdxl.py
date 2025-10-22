from diffusers import StableDiffusionXLPipeline
import torch

pipeline = StableDiffusionXLPipeline.from_single_file("models/waiNSFWIllustrious_v140.safetensors", torch_dtype=torch.bfloat16)
pipeline.to("cuda:0")
generator = torch.Generator("cuda").manual_seed(42)
image = pipeline("1boy, solo, looking at viewer, detailed background, cityscape, night, neon lights", generator=generator).images[0]
image.save("output.png")