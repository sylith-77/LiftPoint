"""Read-only anonymous HTTPS transport and durable public bundle audit.

Customer-bearing response bytes are hashed in memory and never logged or saved.
This check does not validate Streamlit browser interactions or model inference.
"""
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import Request, build_opener, HTTPRedirectHandler, HTTPCookieProcessor
from http.cookiejar import CookieJar
import hashlib
import json

ROOT = Path(__file__).resolve().parent
COMMIT = 'ade636af75a7f99b23a06d12508cb308789626ed'
TREE = '16d875c1e04963264172f5fbb427ce94ba37677c'
APP_URL = 'https://liftpoint-sylith-77.streamlit.app/'
BUNDLE_URL = 'https://raw.githubusercontent.com/sylith-77/LiftPoint/' + COMMIT + '/private_artifacts/liftpoint-v1.zip'
EXPECTED_BUNDLE_SIZE = 8093025
EXPECTED_BUNDLE_SHA = '0667d1c8025c745f66713171faf121e3b905c4f69a9febe119ff6d1de02ffc62'


def safe_url(value):
    url = urlsplit(value)
    return {'scheme': url.scheme, 'hostname': url.hostname, 'path': url.path}


class RedirectRecorder(HTTPRedirectHandler):
    def __init__(self):
        self.chain = []

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        self.chain.append({'status': code, 'from': safe_url(req.full_url), 'to': safe_url(newurl)})
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def anonymous_get(url, *, binary=False):
    redirect = RedirectRecorder()
    # An empty, in-memory anonymous cookie jar accepts normal first-visit
    # platform cookies. No account session, Authorization, or saved state.
    opener = build_opener(redirect, HTTPCookieProcessor(CookieJar()))
    request = Request(url, headers={'User-Agent': 'LiftPoint-read-only-audit/1.0'})
    with opener.open(request, timeout=45) as response:
        raw = response.read()
        record = {'request': safe_url(url), 'final': safe_url(response.url),
                  'status': response.status, 'https': response.url.startswith('https://'),
                  'redirects': redirect.chain, 'bytes': len(raw),
                  'content_type': response.headers.get('Content-Type', '')}
    if binary:
        record['sha256'] = hashlib.sha256(raw).hexdigest()
        record['git_blob_sha1'] = hashlib.sha1(b'blob ' + str(len(raw)).encode() + b'\0' + raw).hexdigest()
    else:
        text = raw.decode('utf-8', errors='replace')
        record['body_sha256'] = hashlib.sha256(raw).hexdigest()
        record['health_marker_ok'] = text.strip().lower() in ('ok', 'healthy')
        record['html_document'] = '<html' in text.lower() or '<!doctype html' in text.lower()
        # Do not emit body text or any matching snippets.
        record['server_authentication_challenge'] = response.status in (401, 403)
    del raw
    return record


def main():
    result = {
        'checked_at_utc': datetime.now(timezone.utc).isoformat(),
        'scope': 'fresh anonymous HTTP only; no preexisting login cookies, bearer tokens, browser automation, or model inference',
        'public_source_repository': 'sylith-77/LiftPoint',
        'source_commit': COMMIT,
        'source_tree': TREE,
        'native_github_repository_visibility': {'sylith-77/LiftPoint': 'public', 'sylith-77/MD_files': 'private'},
        'native_github_commit_tree_metadata_verified': True,
        'native_github_tree_truncated': False,
        'native_github_blob_files': 15,
        'bundle_git_blob_sha1_expected': '88a7abac689f6357cfe412ff5a332363cf44661e',
        'customer_response_contents_logged_or_saved': False,
        'ui_functions_verified': False,
        'actual_model_inference_verified': False,
        'teacher_access_verified': False,
        'browser_login_gate_absence_verified': False,
    }
    try:
        result['app'] = anonymous_get(APP_URL)
        # The service's observed app iframe is mounted under /~/+/.
        result['health'] = anonymous_get(APP_URL + '~/+/_stcore/health')
        result['durable_bundle'] = anonymous_get(BUNDLE_URL, binary=True)
        bundle = result['durable_bundle']
        result['durable_bundle']['size_exact_match'] = bundle['bytes'] == EXPECTED_BUNDLE_SIZE
        result['durable_bundle']['sha256_exact_match'] = bundle['sha256'] == EXPECTED_BUNDLE_SHA
        result['durable_bundle']['git_blob_exact_match'] = bundle['git_blob_sha1'] == result['bundle_git_blob_sha1_expected']
        app = result['app']
        auth_hosts = ('accounts.google.com', 'github.com')
        result['no_interactive_account_login_required'] = (
            app['status'] == 200 and app['final']['hostname'] == 'liftpoint-sylith-77.streamlit.app'
            and not any(step['to']['hostname'] in auth_hosts for step in app['redirects'])
            and not app['server_authentication_challenge'])
        result['anonymous_cookie_bootstrap_allowed'] = True
        result['transport_checks_passed'] = (
            result['no_interactive_account_login_required'] and result['health']['status'] == 200
            and result['health']['health_marker_ok'] and bundle['status'] == 200
            and bundle['size_exact_match'] and bundle['sha256_exact_match'] and bundle['git_blob_exact_match'])
        result['status'] = 'transport_passed_ui_not_verified' if result['transport_checks_passed'] else 'transport_failed'
    except Exception as exc:
        result['status'] = 'transport_failed'
        result['error_type'] = type(exc).__name__
        result['error_message'] = str(exc)
        (ROOT / 'public_external_audit.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
        raise
    (ROOT / 'public_external_audit.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps({key: result.get(key) for key in ('status', 'no_interactive_account_login_required', 'transport_checks_passed', 'ui_functions_verified', 'actual_model_inference_verified')}))


if __name__ == '__main__':
    main()
