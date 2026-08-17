import re
from unittest.mock import patch

import httpx
import pytest

from pydantic_ai import AudioUrl, BinaryContent, DocumentUrl, ImageUrl, VideoUrl
from pydantic_ai.models import UserError, download_item

from ..conftest import IsInstance, IsStr

pytestmark = [pytest.mark.anyio]


@pytest.mark.parametrize(
    ('url', 'protocol'),
    (
        pytest.param(AudioUrl(url='gs://pydantic-ai-dev/openai-alloy.wav', force_download=True), 'gs', id='gs-audio'),
        pytest.param(
            DocumentUrl(url='gs://pydantic-ai-dev/Gemini_1_5_Pro_Technical_Report_Arxiv_1805.pdf', force_download=True),
            'gs',
            id='gs-document',
        ),
        pytest.param(
            ImageUrl(url='gs://pydantic-ai-dev/wikipedia_screenshot.png', force_download=True), 'gs', id='gs-image'
        ),
        pytest.param(
            VideoUrl(url='gs://pydantic-ai-dev/grepit-tiny-video.mp4', force_download=True), 'gs', id='gs-video'
        ),
        pytest.param(AudioUrl(url='s3://my-bucket/audio.wav', force_download=True), 's3', id='s3-audio'),
        pytest.param(DocumentUrl(url='s3://my-bucket/document.pdf', force_download=True), 's3', id='s3-document'),
        pytest.param(ImageUrl(url='s3://my-bucket/image.png', force_download=True), 's3', id='s3-image'),
        pytest.param(VideoUrl(url='s3://my-bucket/video.mp4', force_download=True), 's3', id='s3-video'),
        pytest.param(DocumentUrl(url='file:///etc/passwd', force_download=True), 'file', id='file-document'),
        pytest.param(ImageUrl(url='ftp://ftp.example.com/image.png', force_download=True), 'ftp', id='ftp-image'),
    ),
)
async def test_download_item_raises_user_error_with_unsupported_protocol(
    url: AudioUrl | DocumentUrl | ImageUrl | VideoUrl,
    protocol: str,
) -> None:
    with pytest.raises(ValueError, match=f'URL protocol "{protocol}" is not allowed'):
        _ = await download_item(url, data_format='bytes')


async def test_download_item_raises_user_error_with_youtube_url() -> None:
    with pytest.raises(UserError, match=re.escape('Downloading YouTube videos is not supported.')):
        _ = await download_item(VideoUrl(url='https://youtu.be/lCdaVNyHtjU'), data_format='bytes')


@pytest.mark.parametrize(
    'url',
    (
        ImageUrl(url='https://93.184.215.14/image.png', media_type='image/png'),
        DocumentUrl(url='https://93.184.215.14/doc.pdf', media_type='application/pdf'),
        VideoUrl(url='https://93.184.215.14/video.mp4', media_type='video/mp4'),
        AudioUrl(url='https://93.184.215.14/audio.mp3', media_type='audio/mpeg'),
    ),
)
async def test_download_item_rejects_oversized_body(
    url: AudioUrl | DocumentUrl | ImageUrl | VideoUrl,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """File URL downloads reject response bodies larger than the 50 MiB default limit."""

    def handle_request(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            content=b'x' * 1024,
            headers={'content-type': url.media_type},
            request=request,
        )

    http_client = httpx.AsyncClient(transport=httpx.MockTransport(handle_request))

    def create_http_client(*, timeout: int) -> httpx.AsyncClient:
        return http_client

    monkeypatch.setattr('pydantic_ai._ssrf.create_async_http_client', create_http_client)

    with (
        patch('pydantic_ai.models._MAX_FILE_URL_DOWNLOAD_BYTES', 512),
        pytest.raises(ValueError, match='maximum size of 512 bytes'),
    ):
        await download_item(url, data_format='bytes')


_HTML = b'<!doctype html><html><body><h1>not an image</h1></body></html>'
_PNG = b'\x89PNG\r\n\x1a\n' + b'\x00' * 8
_GIF = b'GIF89a' + b'\x00' * 8
_WEBP = b'RIFF\x24\x00\x00\x00WEBPVP8 '


def _serve(monkeypatch: pytest.MonkeyPatch, content: bytes, content_type: str | None) -> None:
    """Serve `content` under `content_type` for whatever URL `download_item` fetches."""

    def handle_request(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            content=content,
            headers={'content-type': content_type} if content_type is not None else {},
            request=request,
        )

    http_client = httpx.AsyncClient(transport=httpx.MockTransport(handle_request))

    def create_http_client(*, timeout: int) -> httpx.AsyncClient:
        return http_client

    monkeypatch.setattr('pydantic_ai._ssrf.create_async_http_client', create_http_client)


@pytest.mark.parametrize(
    ('content_type', 'content', 'media_type'),
    (
        pytest.param('image/png', _PNG, 'image/png', id='honest-png'),
        pytest.param('image/gif', _GIF, 'image/gif', id='honest-gif'),
        pytest.param('image/webp', _WEBP, 'image/webp', id='honest-webp'),
        pytest.param('application/octet-stream', _PNG, 'image/png', id='octet-stream-carrying-an-image'),
        pytest.param(None, _PNG, 'image/png', id='no-content-type'),
        pytest.param('image/png', None, 'image/jpeg', id='mislabeled-but-genuine-image'),
        pytest.param(' IMAGE/PNG ;charset=binary', _PNG, 'image/png', id='messy-content-type'),
        # We have no signature to check `image/heic` against, so its bytes have to be taken at face value.
        pytest.param('image/heic', _HTML, 'image/heic', id='unverifiable-image-type'),
    ),
)
async def test_download_item_image_media_type_is_taken_from_the_bytes(
    content_type: str | None,
    content: bytes | None,
    media_type: str,
    image_content: BinaryContent,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A downloaded image's media type comes from its own signature, not from the server-controlled header."""
    content = image_content.data if content is None else content
    _serve(monkeypatch, content, content_type)

    downloaded_item = await download_item(ImageUrl(url='https://93.184.215.14/image.png'), data_format='bytes')
    assert downloaded_item == {'data': content, 'data_type': media_type}


@pytest.mark.parametrize(
    ('content_type', 'content'),
    (
        pytest.param('text/html', _HTML, id='honest-html'),
        pytest.param('image/png', _HTML, id='spoofed-image-type'),
        pytest.param('application/octet-stream', _HTML, id='octet-stream-falling-back-to-the-url-extension'),
        pytest.param(None, _HTML, id='no-content-type'),
        pytest.param('image/png', b'', id='empty-body'),
    ),
)
async def test_download_item_rejects_an_image_url_serving_non_image_bytes(
    content_type: str | None,
    content: bytes,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Bytes that aren't an image are never forwarded to a provider as one, however they're labeled."""
    _serve(monkeypatch, content, content_type)

    with pytest.raises(UserError, match='is not a PNG, JPEG, GIF or WebP image'):
        await download_item(ImageUrl(url='https://93.184.215.14/image.png'), data_format='bytes')


async def test_download_item_does_not_verify_non_image_urls(monkeypatch: pytest.MonkeyPatch) -> None:
    """Audio, document and video formats have messy or absent signatures, so they stay out of scope."""
    _serve(monkeypatch, _HTML, 'application/pdf')

    downloaded_item = await download_item(DocumentUrl(url='https://93.184.215.14/doc.pdf'), data_format='bytes')
    assert downloaded_item == {'data': _HTML, 'data_type': 'application/pdf'}


@pytest.mark.vcr()
async def test_download_item_application_octet_stream(disable_ssrf_protection_for_vcr: None) -> None:
    downloaded_item = await download_item(
        VideoUrl(
            url='https://raw.githubusercontent.com/pydantic/pydantic-ai/refs/heads/main/tests/assets/small_video.mp4'
        ),
        data_format='bytes',
    )
    assert downloaded_item['data_type'] == 'video/mp4'
    assert downloaded_item['data'] == IsInstance(bytes)


@pytest.mark.vcr()
async def test_download_item_audio_mpeg(disable_ssrf_protection_for_vcr: None) -> None:
    downloaded_item = await download_item(
        AudioUrl(url='https://smokeshow.helpmanual.io/4l1l1s0s6q4741012x1w/common_voice_en_537507.mp3'),
        data_format='bytes',
    )
    assert downloaded_item['data_type'] == 'audio/mpeg'
    assert downloaded_item['data'] == IsInstance(bytes)


@pytest.mark.vcr()
async def test_download_item_no_content_type(disable_ssrf_protection_for_vcr: None) -> None:
    downloaded_item = await download_item(
        DocumentUrl(url='https://raw.githubusercontent.com/pydantic/pydantic-ai/refs/heads/main/docs/help.md'),
        data_format='text',
    )
    assert downloaded_item['data_type'] == 'text/markdown'
    assert downloaded_item['data'] == IsStr()
