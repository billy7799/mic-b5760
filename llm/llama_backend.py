"""Run both original chat interfaces against the board's local llama.cpp service."""
import json
import urllib.request


class Llama:
    def create_chat_completion(self, *, messages, max_tokens, temperature, stream=False):
        payload = {
            'messages': messages,
            'max_tokens': max_tokens,
            'temperature': temperature,
            'stream': stream,
        }
        request = urllib.request.Request(
            'http://127.0.0.1:18080/v1/chat/completions',
            data=json.dumps(payload, ensure_ascii=False).encode('utf-8'),
            headers={'Content-Type': 'application/json'},
        )
        if stream:
            return self._read_stream(request)

        with urllib.request.urlopen(request, timeout=120) as response:
            return json.load(response)

    @staticmethod
    def _read_stream(request):
        with urllib.request.urlopen(request, timeout=120) as response:
            for raw_line in response:
                if not raw_line.startswith(b'data:'):
                    continue
                data = raw_line[5:].strip()
                if data == b'[DONE]':
                    break
                chunk = json.loads(data)
                if chunk.get('choices'):
                    yield chunk
