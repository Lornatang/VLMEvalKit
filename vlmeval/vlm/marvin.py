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

import numpy as np
import torch
from PIL import Image, ImageOps

from .base import BaseModel


def _sample_video_frames(path, max_frames, max_side):
    """Sample RGB frames at evenly spaced times along the playback timeline.

    Args:
        path (str or os.PathLike): Path to the video file.
        max_frames (int): Maximum number of frames to sample.
        max_side (int): Maximum frame side length in pixels.

    Yields:
        tuple[float, PIL.Image.Image]: Frame timestamp in seconds and its RGB image.

    Raises:
        ValueError: If the video has no frames or its timestamps are invalid.
    """
    from decord import VideoReader, cpu

    reader = VideoReader(os.fspath(path), ctx=cpu(0), num_threads=2)
    if not len(reader):
        raise ValueError(f'Video has no decodable frames: {path}')

    timestamps = reader.get_frame_timestamp(np.arange(len(reader)))[:, 0]
    if not np.isfinite(timestamps).all() or np.any(np.diff(timestamps) < 0):
        raise ValueError(f'Video has invalid frame presentation timestamps: {path}')

    if len(reader) <= max_frames:
        selected = np.arange(len(reader))
    else:
        # Sample across actual elapsed time, including variable-frame-rate clips.
        start, end = timestamps[0], timestamps[-1]
        targets = np.linspace(start, end, max_frames) if max_frames > 1 else [(start + end) / 2]
        right = np.searchsorted(timestamps, targets).clip(max=len(timestamps) - 1)
        left = np.maximum(right - 1, 0)
        nearer_left = targets - timestamps[left] <= timestamps[right] - targets
        selected = np.unique(np.where(nearer_left, left, right))

    # Keep the transient decoded batch small even for high-resolution sources.
    for offset in range(0, len(selected), 4):
        batch = selected[offset:offset + 4]
        for index, array in zip(batch, reader.get_batch(batch).asnumpy()):
            frame = Image.fromarray(array)
            frame.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
            yield float(timestamps[index]), frame


class Marvin(BaseModel):
    """Run text, image, and timestamped video inference with a Marvin export."""

    VARIANTS = ('marvin_muse', 'marvin_spark', 'marvin_verse')
    INSTALL_REQ = True
    INTERLEAVE = True
    # Video datasets may attach subtitles to their own pre-extracted frames.
    VIDEO_LLM = False
    allowed_types = ['text', 'image', 'video']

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
        max_video_frames=32,
        video_frame_max_side=448,
        **model_kwargs,
    ):
        """Load an export and forward extra options to the selected backend.

        Set ``model_path`` in the evaluation config to select the checkpoint.
        ``processor_kwargs`` configures ``AutoProcessor.from_pretrained``.
        Direct video inputs share a frame budget per request and a per-frame
        pixel size limit before standard Marvin image preprocessing.
        """
        from transformers import AutoProcessor

        super().__init__()
        if variant is not None and variant not in self.VARIANTS:
            raise ValueError(f'Unknown Marvin variant {variant!r}.')
        if not model_path:
            raise ValueError('Set model_path in the --config file to a Marvin export.')
        if type(max_video_frames) is not int or not 1 <= max_video_frames <= 64:
            raise ValueError('max_video_frames must be an integer from 1 to 64.')
        if type(video_frame_max_side) is not int or video_frame_max_side <= 0:
            raise ValueError('video_frame_max_side must be a positive integer.')
        self.max_video_frames = max_video_frames
        self.video_frame_max_side = video_frame_max_side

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
        """Render the checkpoint's template and keep images in placeholder order.

        Args:
            message (list[dict]): Ordered text, image, and video inputs.

        Returns:
            tuple[str, list[PIL.Image.Image]]: Rendered prompt and its RGB images.

        Raises:
            ValueError: If there are more videos than available frame slots.
        """
        content = []
        images = []
        video_count = sum(item['type'] == 'video' for item in message)
        if video_count > self.max_video_frames:
            raise ValueError(
                f'Video request has {video_count} files for a '
                f'{self.max_video_frames}-frame budget.'
            )
        if video_count:
            frames_per_video, extra_frames = divmod(self.max_video_frames, video_count)
            video_index = 0
        for item in message:
            if item['type'] == 'text':
                content.append({'type': 'text', 'text': item['value']})
            elif item['type'] == 'video':
                frame_budget = frames_per_video + int(video_index < extra_frames)
                video_index += 1
                samples = _sample_video_frames(
                    item['value'], frame_budget, self.video_frame_max_side,
                )
                for timestamp, frame in samples:
                    content.append({'type': 'text', 'text': f'\nFrame at {timestamp:.3f} s\n'})
                    images.append(frame)
                    content.append({'type': 'image'})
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
