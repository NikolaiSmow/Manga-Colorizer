"""
API-Based Manga Colorization

Fast, high-quality colorization using cloud APIs.
No local GPU required. Targets <10 second response times.

Supported providers:
- FAL.ai (~1-3 seconds) - Fastest
- Replicate (~2-5 seconds) - Most model variety
- Stability AI (~3-5 seconds) - Official SD API
"""

import os
import base64
import requests
import time
from io import BytesIO
from PIL import Image
import numpy as np
from typing import Optional, Literal
from abc import ABC, abstractmethod


class APIColorizerBase(ABC):
    """Base class for API-based colorization."""

    def __init__(self, api_key: str = None):
        self.api_key = api_key or self._get_api_key_from_env()

    @abstractmethod
    def _get_api_key_from_env(self) -> str:
        pass

    @abstractmethod
    def colorize(self, image: np.ndarray, prompt: str = None) -> np.ndarray:
        pass

    def _numpy_to_base64(self, image: np.ndarray, format: str = "PNG") -> str:
        """Convert numpy array to base64 string."""
        pil_img = Image.fromarray(image)
        buffer = BytesIO()
        pil_img.save(buffer, format=format)
        return base64.b64encode(buffer.getvalue()).decode("utf-8")

    def _numpy_to_data_uri(self, image: np.ndarray, format: str = "png") -> str:
        """Convert numpy array to data URI."""
        b64 = self._numpy_to_base64(image, format.upper())
        return f"data:image/{format};base64,{b64}"

    def _base64_to_numpy(self, b64_string: str) -> np.ndarray:
        """Convert base64 string to numpy array."""
        img_data = base64.b64decode(b64_string)
        pil_img = Image.open(BytesIO(img_data))
        return np.array(pil_img.convert("RGB"))

    def _url_to_numpy(self, url: str) -> np.ndarray:
        """Download image from URL and convert to numpy array."""
        response = requests.get(url, timeout=30)
        response.raise_for_status()
        pil_img = Image.open(BytesIO(response.content))
        return np.array(pil_img.convert("RGB"))

    def _get_default_prompt(self) -> str:
        return (
            "masterpiece, best quality, highly detailed colored manga panel, "
            "vibrant colors, professional anime coloring, detailed shading"
        )

    def _get_default_negative_prompt(self) -> str:
        return (
            "grayscale, monochrome, black and white, sketch, lineart only, "
            "lowres, bad quality, blurry, watermark"
        )


class FalColorizer(APIColorizerBase):
    """
    FAL.ai colorization - FASTEST option (~1-3 seconds).

    Uses FAL's optimized inference infrastructure.
    Sign up at: https://fal.ai/
    """

    def __init__(self, api_key: str = None):
        super().__init__(api_key)
        self.base_url = "https://fal.run"

    def _get_api_key_from_env(self) -> str:
        return os.environ.get("FAL_KEY") or os.environ.get("FAL_API_KEY")

    def colorize(
        self,
        image: np.ndarray,
        prompt: str = None,
        num_steps: int = 15,
        guidance_scale: float = 7.0,
        controlnet_scale: float = 0.75
    ) -> np.ndarray:
        """
        Colorize using FAL.ai's fast ControlNet inference.

        Args:
            image: Input B&W manga image as numpy array
            prompt: Color guidance prompt
            num_steps: Inference steps (less = faster, 15-20 is good)
            guidance_scale: Prompt adherence (7-8 typical)
            controlnet_scale: How much to preserve lineart (0.7-0.85)

        Returns:
            Colorized image as numpy array
        """
        if not self.api_key:
            raise ValueError("FAL_KEY environment variable not set")

        prompt = prompt or self._get_default_prompt()
        image_uri = self._numpy_to_data_uri(image)

        # Use FAL's ControlNet lineart model
        endpoint = f"{self.base_url}/fal-ai/fast-sdxl-controlnet-lineart"

        headers = {
            "Authorization": f"Key {self.api_key}",
            "Content-Type": "application/json"
        }

        payload = {
            "image_url": image_uri,
            "prompt": prompt,
            "negative_prompt": self._get_default_negative_prompt(),
            "num_inference_steps": num_steps,
            "guidance_scale": guidance_scale,
            "controlnet_conditioning_scale": controlnet_scale,
            "num_images": 1,
            "enable_safety_checker": False,
            "sync_mode": True  # Wait for result
        }

        start_time = time.time()
        response = requests.post(endpoint, headers=headers, json=payload, timeout=60)

        if response.status_code != 200:
            raise RuntimeError(f"FAL API error: {response.status_code} - {response.text}")

        result = response.json()
        elapsed = time.time() - start_time
        print(f"[+] FAL colorization completed in {elapsed:.2f}s")

        # Get result image
        if "images" in result and len(result["images"]) > 0:
            image_url = result["images"][0]["url"]
            return self._url_to_numpy(image_url)
        else:
            raise RuntimeError(f"No image in FAL response: {result}")


class ReplicateColorizer(APIColorizerBase):
    """
    Replicate colorization - Good balance of speed and quality (~2-5 seconds).

    Wide variety of models available.
    Sign up at: https://replicate.com/
    """

    def __init__(self, api_key: str = None, model: str = None):
        super().__init__(api_key)
        # Default to a fast ControlNet lineart model
        self.model = model or "jagilley/controlnet-lineart"
        self.model_version = "c1d7a782e4c64c599b3c5ca2e4d24ded2e94a5ca76c48e6df08a8c9fc7c927a9"

    def _get_api_key_from_env(self) -> str:
        return os.environ.get("REPLICATE_API_TOKEN")

    def colorize(
        self,
        image: np.ndarray,
        prompt: str = None,
        num_steps: int = 20,
        guidance_scale: float = 7.5
    ) -> np.ndarray:
        """
        Colorize using Replicate's hosted models.
        """
        if not self.api_key:
            raise ValueError("REPLICATE_API_TOKEN environment variable not set")

        prompt = prompt or self._get_default_prompt()
        image_uri = self._numpy_to_data_uri(image)

        headers = {
            "Authorization": f"Token {self.api_key}",
            "Content-Type": "application/json"
        }

        # Create prediction
        payload = {
            "version": self.model_version,
            "input": {
                "image": image_uri,
                "prompt": prompt,
                "num_inference_steps": num_steps,
                "guidance_scale": guidance_scale,
                "negative_prompt": self._get_default_negative_prompt()
            }
        }

        start_time = time.time()

        # Start prediction
        response = requests.post(
            "https://api.replicate.com/v1/predictions",
            headers=headers,
            json=payload,
            timeout=30
        )

        if response.status_code != 201:
            raise RuntimeError(f"Replicate API error: {response.status_code} - {response.text}")

        prediction = response.json()
        prediction_url = prediction["urls"]["get"]

        # Poll for completion
        while True:
            response = requests.get(prediction_url, headers=headers, timeout=30)
            prediction = response.json()
            status = prediction["status"]

            if status == "succeeded":
                break
            elif status == "failed":
                raise RuntimeError(f"Replicate prediction failed: {prediction.get('error')}")
            elif status == "canceled":
                raise RuntimeError("Replicate prediction was canceled")

            time.sleep(0.5)

            if time.time() - start_time > 60:
                raise TimeoutError("Replicate prediction timed out after 60s")

        elapsed = time.time() - start_time
        print(f"[+] Replicate colorization completed in {elapsed:.2f}s")

        # Get result
        output = prediction["output"]
        if isinstance(output, list):
            output = output[0]
        return self._url_to_numpy(output)


class StabilityColorizer(APIColorizerBase):
    """
    Stability AI colorization - Official SD API (~3-5 seconds).

    Reliable and well-documented.
    Sign up at: https://platform.stability.ai/
    """

    def __init__(self, api_key: str = None):
        super().__init__(api_key)
        self.base_url = "https://api.stability.ai"

    def _get_api_key_from_env(self) -> str:
        return os.environ.get("STABILITY_API_KEY")

    def colorize(
        self,
        image: np.ndarray,
        prompt: str = None,
        strength: float = 0.75,
        cfg_scale: float = 7.0,
        steps: int = 25
    ) -> np.ndarray:
        """
        Colorize using Stability AI's img2img API.
        """
        if not self.api_key:
            raise ValueError("STABILITY_API_KEY environment variable not set")

        prompt = prompt or self._get_default_prompt()

        # Prepare image
        pil_img = Image.fromarray(image)

        # Resize to supported dimensions (must be multiple of 64)
        width, height = pil_img.size
        new_width = min(1024, (width // 64) * 64)
        new_height = min(1024, (height // 64) * 64)
        if new_width == 0: new_width = 64
        if new_height == 0: new_height = 64

        original_size = pil_img.size
        pil_img = pil_img.resize((new_width, new_height), Image.LANCZOS)

        buffer = BytesIO()
        pil_img.save(buffer, format="PNG")
        buffer.seek(0)

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Accept": "application/json"
        }

        start_time = time.time()

        response = requests.post(
            f"{self.base_url}/v1/generation/stable-diffusion-xl-1024-v1-0/image-to-image",
            headers=headers,
            files={"init_image": buffer},
            data={
                "text_prompts[0][text]": prompt,
                "text_prompts[0][weight]": 1.0,
                "text_prompts[1][text]": self._get_default_negative_prompt(),
                "text_prompts[1][weight]": -1.0,
                "cfg_scale": cfg_scale,
                "samples": 1,
                "steps": steps,
                "image_strength": strength
            },
            timeout=60
        )

        if response.status_code != 200:
            raise RuntimeError(f"Stability API error: {response.status_code} - {response.text}")

        elapsed = time.time() - start_time
        print(f"[+] Stability colorization completed in {elapsed:.2f}s")

        result = response.json()
        img_b64 = result["artifacts"][0]["base64"]
        result_img = self._base64_to_numpy(img_b64)

        # Resize back to original
        result_pil = Image.fromarray(result_img)
        result_pil = result_pil.resize(original_size, Image.LANCZOS)

        return np.array(result_pil)


class TogetherColorizer(APIColorizerBase):
    """
    Together.ai colorization - Fast and affordable.

    Sign up at: https://together.ai/
    """

    def __init__(self, api_key: str = None):
        super().__init__(api_key)
        self.base_url = "https://api.together.xyz"

    def _get_api_key_from_env(self) -> str:
        return os.environ.get("TOGETHER_API_KEY")

    def colorize(
        self,
        image: np.ndarray,
        prompt: str = None,
        steps: int = 20,
        guidance_scale: float = 7.5
    ) -> np.ndarray:
        """
        Colorize using Together.ai's image API.
        """
        if not self.api_key:
            raise ValueError("TOGETHER_API_KEY environment variable not set")

        prompt = prompt or self._get_default_prompt()
        image_b64 = self._numpy_to_base64(image)

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }

        # Together uses img2img style
        payload = {
            "model": "stabilityai/stable-diffusion-xl-base-1.0",
            "prompt": prompt,
            "negative_prompt": self._get_default_negative_prompt(),
            "image": image_b64,
            "steps": steps,
            "guidance_scale": guidance_scale,
            "strength": 0.75,
            "n": 1
        }

        start_time = time.time()

        response = requests.post(
            f"{self.base_url}/v1/images/generations",
            headers=headers,
            json=payload,
            timeout=60
        )

        if response.status_code != 200:
            raise RuntimeError(f"Together API error: {response.status_code} - {response.text}")

        elapsed = time.time() - start_time
        print(f"[+] Together colorization completed in {elapsed:.2f}s")

        result = response.json()
        img_b64 = result["data"][0]["b64_json"]
        return self._base64_to_numpy(img_b64)


# Provider registry
PROVIDERS = {
    "fal": FalColorizer,
    "replicate": ReplicateColorizer,
    "stability": StabilityColorizer,
    "together": TogetherColorizer
}


def create_api_colorizer(
    provider: Literal["fal", "replicate", "stability", "together"] = "fal",
    api_key: str = None
) -> APIColorizerBase:
    """
    Factory function to create an API colorizer.

    Args:
        provider: API provider ("fal", "replicate", "stability", "together")
        api_key: API key (optional, will check environment variables)

    Returns:
        Configured colorizer instance
    """
    if provider not in PROVIDERS:
        raise ValueError(f"Unknown provider: {provider}. Available: {list(PROVIDERS.keys())}")

    return PROVIDERS[provider](api_key=api_key)
