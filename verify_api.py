import requests
import time
import sys
import io
from PIL import Image

BASE_URL = "http://127.0.0.1:8000"

def test_health():
    print("[TEST] Checking health endpoint...")
    try:
        resp = requests.get(f"{BASE_URL}/health", timeout=5)
        if resp.status_code == 200:
            print("  [PASS] Health check ok:", resp.json())
            return True
        else:
            print("  [FAIL] Status code:", resp.status_code)
            return False
    except Exception as e:
        print("  [FAIL] Connection failed:", e)
        return False

def test_upload_inspection():
    print("[TEST] Testing image upload and inspection...")
    # Create a dummy image (100x100 RGB)
    img = Image.new('RGB', (100, 100), color = 'green')
    img_byte_arr = io.BytesIO()
    img.save(img_byte_arr, format='JPEG')
    img_byte_arr.seek(0)

    files = {'file': ('test_image.jpg', img_byte_arr, 'image/jpeg')}
    data = {'uploader_id': 'verifier', 'locale': 'en'}
    
    try:
        resp = requests.post(f"{BASE_URL}/upload/file", files=files, data=data, timeout=30)
        if resp.status_code == 200:
            result = resp.json()
            print("  [PASS] Upload success:", result.get("status"))
            print("  [INFO] Model Result:", result.get("model_result"))
            return True
        else:
            print("  [FAIL] Upload failed:", resp.status_code, resp.text)
            return False
    except Exception as e:
        print("  [FAIL] Upload error:", e)
        return False

def run_tests():
    if not test_health():
        print("Health check failed. Aborting.")
        sys.exit(1)
    
    print("[INFO] Waiting for model to settle...")
    time.sleep(5)
    
    if test_upload_inspection():
        print("[SUCCESS] Full verification passed.")
    else:
        print("[FAIL] Verification incomplete.")
        sys.exit(1)

if __name__ == "__main__":
    run_tests()
