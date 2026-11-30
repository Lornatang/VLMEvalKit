import re

from vlmeval.smp import toliststr

from .image_vqa import MMVet

IMAGE_NAME = re.compile(r'v2_[0-9]+_[0-9]+\.(?:png|jpg|jpeg)', re.I)


class MMVetV2(MMVet):
    """MM-Vet v2 with interleaved image and text prompts from a local TSV."""

    DATASET_URL = {'MMVetV2': ''}
    DATASET_MD5 = {}
    EXTRA_CAPABILITIES = ('seq',)

    def build_prompt(self, line):
        if isinstance(line, int):
            line = self.data.iloc[line]
        paths = toliststr(line['image_path']) if self.meta_only else self.dump_image(line)
        parts = str(line['question']).split('<IMG>')
        messages = []
        image_index = 0
        for index, part in enumerate(parts):
            if index and IMAGE_NAME.fullmatch(part.strip()):
                if image_index >= len(paths):
                    raise ValueError('MM-Vet v2 question has more image markers than images.')
                messages.append(dict(type='image', value=paths[image_index]))
                image_index += 1
            elif part.strip():
                text = part.strip() if index else part
                if messages and messages[-1]['type'] == 'text':
                    messages[-1]['value'] += '\n' + text
                else:
                    messages.append(dict(type='text', value=text))
        if image_index != len(paths):
            raise ValueError(f'MM-Vet v2 question has {len(paths) - image_index} unused images.')
        return messages
