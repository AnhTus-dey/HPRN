"""
Robust mini-ImageNet downloader with multiple fallback sources
"""
import os
import pickle
import requests
from tqdm import tqdm


def download_file(url, output_path, chunk_size=8192):
    """Download file with progress bar"""
    response = requests.get(url, stream=True, timeout=30)
    total_size = int(response.headers.get('content-length', 0))
    
    with open(output_path, 'wb') as f:
        with tqdm(total=total_size, unit='B', unit_scale=True) as pbar:
            for chunk in response.iter_content(chunk_size=chunk_size):
                if chunk:
                    f.write(chunk)
                    pbar.update(len(chunk))


def download_miniimagenet_robust():
    """Download mini-ImageNet with fallback sources"""
    
    data_dir = './data/mini-imagenet'
    os.makedirs(data_dir, exist_ok=True)
    
    print("="*70)
    print("DOWNLOADING MINI-IMAGENET (ROBUST)")
    print("="*70)
    
    # Multiple sources for each file
    sources = {
        'train.pkl': [
            'https://www.dropbox.com/s/9g8c6w345s2ek03/mini-imagenet-cache-train.pkl?dl=1',
            'https://github.com/yaoyao-liu/mini-imagenet-tools/releases/download/1.0/train.pkl',
            'https://mtl.yyliu.net/download/miniimagenet/train.pkl'
        ],
        'val.pkl': [
            'https://www.dropbox.com/s/ip1b7se3gij3r1b/mini-imagenet-cache-val.pkl?dl=1',
            'https://drive.google.com/uc?id=1KY5e491bkLFqJDp0-UWou3463Mo8AOco&export=download'
        ],
        'test.pkl': [
            'https://www.dropbox.com/s/xkqjfvvbywuji5e/mini-imagenet-cache-test.pkl?dl=1',
            'https://drive.google.com/uc?id=1wpmY-hmiJUUlRBkO9ZDCXAcIpHEFdOhD&export=download'
        ]
    }
    
    for filename, urls in sources.items():
        output_path = os.path.join(data_dir, filename)
        
        if os.path.exists(output_path):
            print(f"\n✅ {filename} already exists")
            continue
        
        print(f"\n📥 Downloading {filename}...")
        
        success = False
        for i, url in enumerate(urls, 1):
            print(f"   Trying source {i}/{len(urls)}...")
            
            try:
                download_file(url, output_path)
                
                # Verify it's a valid pickle
                with open(output_path, 'rb') as f:
                    pickle.load(f, encoding='latin1')
                
                print(f"   ✅ Success!")
                success = True
                break
                
            except Exception as e:
                print(f"   ❌ Failed: {str(e)[:50]}")
                if os.path.exists(output_path):
                    os.remove(output_path)
                continue
        
        if not success:
            print(f"\n⚠️  Could not download {filename}")
            print(f"   Please download manually from:")
            print(f"   https://github.com/yaoyao-liu/mini-imagenet-tools")
    
    # Verify all files
    print("\n" + "="*70)
    print("VERIFICATION")
    print("="*70)
    
    all_exist = True
    expected_structure = {
        'train.pkl': (64, 38400),
        'val.pkl': (16, 9600),
        'test.pkl': (20, 12000)
    }
    
    for filename, (exp_classes, exp_images) in expected_structure.items():
        path = os.path.join(data_dir, filename)
        
        if os.path.exists(path):
            try:
                size_mb = os.path.getsize(path) / (1024**2)
                
                with open(path, 'rb') as f:
                    data = pickle.load(f, encoding='latin1')
                
                n_images = len(data['image_data'])
                n_classes = len(data['class_dict'])
                
                status = "✅" if (n_classes == exp_classes and n_images == exp_images) else "⚠️"
                
                print(f"{status} {filename:12s} | {size_mb:6.1f} MB | "
                      f"{n_classes:3d} classes | {n_images:6d} images")
                
                if n_classes != exp_classes or n_images != exp_images:
                    print(f"   Expected: {exp_classes} classes, {exp_images} images")
                    all_exist = False
                    
            except Exception as e:
                print(f"❌ {filename:12s} | CORRUPTED: {str(e)[:50]}")
                all_exist = False
        else:
            print(f"❌ {filename:12s} | MISSING")
            all_exist = False
    
    if all_exist:
        print("\n🎉 mini-ImageNet ready!")
        print("▶️  Run: python HPRN_miniImageNet.py")
    else:
        print("\n⚠️  Some files are missing/corrupted")
        print("\n📥 MANUAL DOWNLOAD:")
        print("1. Visit: https://github.com/yaoyao-liu/mini-imagenet-tools")
        print("2. Download train.pkl, val.pkl, test.pkl")
        print("3. Place in: ./data/mini-imagenet/")
        print("\nOr try:")
        print("   pip install huggingface_hub")
        print("   python download_from_huggingface.py")


if __name__ == '__main__':
    try:
        import requests
        from tqdm import tqdm
    except ImportError:
        print("❌ Required packages not installed")
        print("📦 Install: pip install requests tqdm")
        exit(1)
    
    download_miniimagenet_robust()