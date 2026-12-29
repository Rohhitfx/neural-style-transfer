import os
import re
import secrets
import time
import uuid
from pathlib import Path

import torch
from flask import (
    Flask,
    jsonify,
    render_template,
    request,
    send_from_directory,
)
from flask_wtf import FlaskForm
from PIL import Image, ImageOps, UnidentifiedImageError
from torchvision import transforms
from werkzeug.exceptions import RequestEntityTooLarge
from wtforms import FileField, FloatField, HiddenField, SubmitField

from utils.models import Decoder, VGGEncoder
from utils.utils import adaptive_instance_normalization

BASE_DIR = Path(__file__).resolve().parent
UPLOAD_FOLDER = BASE_DIR / 'static' / 'uploads'
EXAMPLES_FOLDER = BASE_DIR / 'examples'
VGG_PATH = BASE_DIR / 'vgg_normalised.pth'
DECODER_PATH = BASE_DIR / 'experiment' / 'final_exp' / 'decoder_final.pth'

ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}
SAFE_FILENAME_RE = re.compile(r'^[a-f0-9]{32}\.(png|jpg|jpeg)$')
MAX_UPLOAD_MB = int(os.environ.get('MAX_UPLOAD_MB', '10'))
MAX_SAVED_DIM = 1024
MAX_INFERENCE_DIM = 512
MAX_UPLOAD_FILES = 60
UPLOAD_TTL_SECONDS = 3600

app = Flask(__name__)
app.config['SECRET_KEY'] = os.environ.get('SECRET_KEY') or secrets.token_hex(32)
app.config['UPLOAD_FOLDER'] = str(UPLOAD_FOLDER)
app.config['EXAMPLES_FOLDER'] = str(EXAMPLES_FOLDER)
app.config['ALLOWED_EXTENSIONS'] = ALLOWED_EXTENSIONS
app.config['MAX_CONTENT_LENGTH'] = MAX_UPLOAD_MB * 1024 * 1024

UPLOAD_FOLDER.mkdir(parents=True, exist_ok=True)


class UploadForm(FlaskForm):
    content = FileField('Content Image')
    style = FileField('Style Image')
    content_path = HiddenField()
    style_path = HiddenField()
    alpha = FloatField('Alpha', default=1.0)
    submit = SubmitField('Transfer Style')


device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

encoder = VGGEncoder(str(VGG_PATH), map_location=device).to(device)
decoder = Decoder().to(device)
decoder.load_state_dict(
    torch.load(str(DECODER_PATH), map_location=device, weights_only=True)
)

encoder.eval()
decoder.eval()


def allowed_file(filename: str) -> bool:
    return (
        '.' in filename
        and filename.rsplit('.', 1)[1].lower() in app.config['ALLOWED_EXTENSIONS']
    )


def get_extension(filename: str) -> str:
    ext = filename.rsplit('.', 1)[1].lower()
    return '.jpg' if ext == 'jpeg' else f'.{ext}'


def is_safe_upload_name(filename: str) -> bool:
    if not filename or not SAFE_FILENAME_RE.match(filename):
        return False
    return (UPLOAD_FOLDER / filename).is_file()


def resize_max_side(image: Image.Image, max_dim: int) -> Image.Image:
    width, height = image.size
    if max(width, height) <= max_dim:
        return image
    image = image.copy()
    image.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
    return image


def cleanup_old_uploads() -> None:
    try:
        now = time.time()
        files = [
            p for p in UPLOAD_FOLDER.iterdir()
            if p.is_file() and SAFE_FILENAME_RE.match(p.name)
        ]
        for path in files:
            if now - path.stat().st_mtime > UPLOAD_TTL_SECONDS:
                path.unlink(missing_ok=True)
        files = [
            p for p in UPLOAD_FOLDER.iterdir()
            if p.is_file() and SAFE_FILENAME_RE.match(p.name)
        ]
        if len(files) > MAX_UPLOAD_FILES:
            files.sort(key=lambda p: p.stat().st_mtime)
            for path in files[:-MAX_UPLOAD_FILES]:
                path.unlink(missing_ok=True)
    except OSError:
        pass


def save_uploaded_image(file_storage) -> str:
    ext = get_extension(file_storage.filename)
    unique_name = f'{uuid.uuid4().hex}{ext}'
    dest = UPLOAD_FOLDER / unique_name
    image = Image.open(file_storage.stream)
    image = ImageOps.exif_transpose(image).convert('RGB')
    image = resize_max_side(image, MAX_SAVED_DIM)
    save_format = 'PNG' if ext == '.png' else 'JPEG'
    save_kwargs = {'quality': 92} if save_format == 'JPEG' else {}
    image.save(dest, format=save_format, **save_kwargs)
    return unique_name


def style_transfer(content_image, style_image, encoder, decoder, alpha, device):
    content_image = resize_max_side(content_image, MAX_INFERENCE_DIM)
    style_image = resize_max_side(style_image, MAX_INFERENCE_DIM)

    to_tensor = transforms.ToTensor()
    content_tensor = to_tensor(content_image).unsqueeze(0).to(device)
    style_tensor = to_tensor(style_image).unsqueeze(0).to(device)

    with torch.no_grad():
        content_feats = encoder(content_tensor, is_test=True)
        style_feats = encoder(style_tensor, is_test=True)

        stylized_feats = adaptive_instance_normalization(content_feats, style_feats)
        stylized_feats = alpha * stylized_feats + (1.0 - alpha) * content_feats

        stylized_image = decoder(stylized_feats)

    return stylized_image


def save_output_image(tensor: torch.Tensor, path: Path) -> None:
    image = tensor.detach().cpu().squeeze(0).clamp(0, 1)
    pil_image = transforms.ToPILImage()(image)
    pil_image.save(path, format='JPEG', quality=92)


@app.errorhandler(RequestEntityTooLarge)
def handle_file_too_large(_error):
    form = UploadForm()
    return (
        render_template(
            'index.html',
            form=form,
            result_image=None,
            content_image=None,
            style_image=None,
            alpha_value=1.0,
            error=f'Uploaded files exceed the {MAX_UPLOAD_MB} MB limit. Please choose smaller images.',
        ),
        413,
    )


@app.route('/health', methods=['GET'])
def health():
    return jsonify(
        {
            'status': 'ok',
            'device': str(device),
            'models_loaded': encoder is not None and decoder is not None,
        }
    ), 200


@app.route('/', methods=['GET', 'POST'])
def index():
    form = UploadForm()
    result_image = None
    content_filename = None
    style_filename = None
    error = None
    alpha_value = 1.0

    if form.validate_on_submit():
        cleanup_old_uploads()
        try:
            alpha_raw = form.alpha.data if form.alpha.data is not None else 1.0
            alpha_value = max(0.0, min(1.0, float(alpha_raw)))
        except (TypeError, ValueError):
            alpha_value = 1.0

        try:
            if form.content.data and form.content.data.filename:
                if not allowed_file(form.content.data.filename):
                    error = 'Content image must be a PNG, JPG, or JPEG file.'
                else:
                    content_filename = save_uploaded_image(form.content.data)
                    form.content_path.data = content_filename
            elif is_safe_upload_name(form.content_path.data or ''):
                content_filename = form.content_path.data

            if not error:
                if form.style.data and form.style.data.filename:
                    if not allowed_file(form.style.data.filename):
                        error = 'Style image must be a PNG, JPG, or JPEG file.'
                    else:
                        style_filename = save_uploaded_image(form.style.data)
                        form.style_path.data = style_filename
                elif is_safe_upload_name(form.style_path.data or ''):
                    style_filename = form.style_path.data
        except (UnidentifiedImageError, OSError):
            error = 'One of the uploaded files is not a valid image.'

        if not error and content_filename and style_filename:
            content_path = UPLOAD_FOLDER / content_filename
            style_path = UPLOAD_FOLDER / style_filename
            try:
                with Image.open(content_path) as c_img, Image.open(style_path) as s_img:
                    content_image = c_img.convert('RGB')
                    style_image = s_img.convert('RGB')

                stylized_image = style_transfer(
                    content_image,
                    style_image,
                    encoder,
                    decoder,
                    alpha_value,
                    device,
                )

                result_filename = f'{uuid.uuid4().hex}.jpg'
                save_output_image(stylized_image, UPLOAD_FOLDER / result_filename)
                result_image = result_filename
            except Exception as exc:
                app.logger.exception('Style transfer failed')
                error = f'Style transfer failed: {exc}'
        elif not error:
            if not content_filename and not style_filename:
                error = 'Please upload both a content image and a style image.'
            elif not content_filename:
                error = 'Please upload a content image.'
            else:
                error = 'Please upload a style image.'
    elif request.method == 'POST':
        error = 'Invalid form submission. Please refresh and try again.'

    return render_template(
        'index.html',
        form=form,
        result_image=result_image,
        content_image=content_filename,
        style_image=style_filename,
        alpha_value=alpha_value,
        error=error,
    )


@app.route('/uploads/<filename>')
def send_image(filename):
    if not is_safe_upload_name(filename):
        return jsonify({'error': 'File not found'}), 404
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)


@app.route('/examples/<path:filename>')
def send_example(filename):
    return send_from_directory(app.config['EXAMPLES_FOLDER'], filename)


if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    debug = os.environ.get('FLASK_DEBUG', 'false').lower() in ('1', 'true', 'yes')
    app.run(host='0.0.0.0', port=port, debug=debug)
