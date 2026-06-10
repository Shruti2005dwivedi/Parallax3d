"""
Pre-download MiDaS model with trusted repositories
"""
import torch
import os

# Set environment variable to trust repositories
os.environ['TORCH_HOME'] = os.path.expanduser('~/.cache/torch')

print("Downloading MiDaS_small model...")
print("This is a one-time download (~50MB)")

try:
    # Load with trust_repo=True to bypass the prompt
    model = torch.hub.load(
        "intel-isl/MiDaS",
        "MiDaS_small",
        pretrained=True,
        trust_repo=True,
        force_reload=False
    )
    print("✅ MiDaS_small model downloaded successfully!")
    
    # Also download transforms
    transforms = torch.hub.load(
        "intel-isl/MiDaS",
        "transforms",
        trust_repo=True,
        force_reload=False
    )
    print("✅ MiDaS transforms downloaded successfully!")
    
    print("\n🎉 All models are ready!")
    print("The enhanced dashboard will now work instantly.")
    
except Exception as e:
    print(f"❌ Error: {str(e)}")
    import traceback
    traceback.print_exc()
