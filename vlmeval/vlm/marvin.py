# Copyright Larry. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 (the "License");
#   you may not use this file except in compliance with the License.
#   You may obtain a copy of the License at
#
#       http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
import os

import torch
from PIL import Image, ImageOps

from .base import BaseModel


class Marvin(BaseModel):
    """Run image and text inference with a standalone Marvin Hugging Face export."""

    VARIANTS = ('marvin_muse', 'marvin_spark', 'marvin_verse')
    INSTALL_REQ = True
    INTERLEAVE = True
    allowed_types = ['text', 'image']

    def __init__(
        self,
        model_path=None,
        *,
        variant=None,
        use_vllm=False,
        max_new_tokens=4096,
        temperature=0.0,
        top_p=1.0,
        top_k=0,
        repetition_penalty=1.0,
        system_prompt=None,
        processor_kwargs=None,
        **model_kwargs,
    ):
        """Load an export and forward extra options to the selected backend.

        The registered variants read their checkpoint path from
        ``<VARIANT>_MODEL_PATH`` when ``model_path`` is omitted.
        ``processor_kwargs`` configures ``AutoProcessor.from_pretrained``.
        """
        from transformers import AutoProcessor

        super().__init__()
        if variant is not None and variant not in self.VARIANTS:
            raise ValueError(f'Unknown Marvin variant {variant!r}.')
        if model_path is None and variant is not None:
            env_key = f'{variant.upper()}_MODEL_PATH'
            model_path = os.getenv(env_key)
            if not model_path:
                raise ValueError(f'Set {env_key} or provide model_path in the evaluation config.')
        if not model_path:
            raise ValueError('model_path must point to an exported Marvin checkpoint.')

        model_kwargs.setdefault('trust_remote_code', True)
        shared_options = (
            'trust_remote_code', 'revision', 'code_revision', 'token', 'cache_dir',
            'local_files_only',
        )
        processor_options = {
            key: model_kwargs[key] for key in shared_options if key in model_kwargs
        }
        if use_vllm and 'hf_token' in model_kwargs:
            processor_options['token'] = model_kwargs['hf_token']
        processor_options.update(processor_kwargs or {})
        self.processor = AutoProcessor.from_pretrained(model_path, **processor_options)
        actual_variant = getattr(self.processor, 'model_type', None)
        if actual_variant not in self.VARIANTS or variant not in (None, actual_variant):
            expected = variant or ', '.join(self.VARIANTS)
            raise ValueError(
                f'Expected Marvin variant {expected}, got {actual_variant!r} at {model_path!r}.'
            )

        self.system_prompt = system_prompt
        self.use_vllm = use_vllm
        if use_vllm:
            from vllm import LLM, SamplingParams

            os.environ.setdefault('VLLM_WORKER_MULTIPROC_METHOD', 'spawn')
            self.llm = LLM(model=model_path, **model_kwargs)
            self.sampling_params = SamplingParams(
                max_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k or -1,
                repetition_penalty=repetition_penalty,
            )
        else:
            from transformers import AutoModelForCausalLM

            model_kwargs.setdefault('dtype', 'auto')
            model_kwargs.setdefault('device_map', 'auto')
            self.model = AutoModelForCausalLM.from_pretrained(model_path, **model_kwargs).eval()
            self.generate_kwargs = dict(
                max_new_tokens=max_new_tokens,
                do_sample=temperature > 0,
                repetition_penalty=repetition_penalty,
            )
            if temperature > 0:
                self.generate_kwargs.update(temperature=temperature, top_p=top_p, top_k=top_k)

    def _prepare_prompt(self, message):
        """Render the checkpoint's template and keep images in placeholder order."""
        content = []
        images = []
        for item in message:
            if item['type'] == 'text':
                content.append({'type': 'text', 'text': item['value']})
            else:
                with Image.open(item['value']) as image:
                    images.append(ImageOps.exif_transpose(image).convert('RGB'))
                content.append({'type': 'image'})

        messages = []
        if self.system_prompt is not None:
            messages.append({'role': 'system', 'content': self.system_prompt})
        messages.append({'role': 'user', 'content': content})
        prompt = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True,
        )
        return prompt, images

    def generate_inner(self, message, dataset=None):
        prompt, images = self._prepare_prompt(message)
        if self.use_vllm:
            request = {'prompt': prompt}
            if images:
                request['multi_modal_data'] = {'image': images}
            result = self.llm.generate(
                request, sampling_params=self.sampling_params, use_tqdm=False,
            )
            return result[0].outputs[0].text.strip()

        inputs = self.processor(text=prompt, images=images or None, return_tensors='pt')
        inputs = inputs.to(self.model.device)
        with torch.inference_mode():
            output = self.model.generate(**inputs, **self.generate_kwargs)
        sequences = getattr(output, 'sequences', output)
        # Current Marvin exports return the original prompt prefix for image inputs too.
        completion = sequences[:, inputs['input_ids'].shape[-1]:]
        return self.processor.batch_decode(
            completion, skip_special_tokens=True, clean_up_tokenization_spaces=False,
        )[0].strip()
