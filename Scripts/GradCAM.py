import os
import torch
import torch.nn.functional as F
from torchvision.utils import save_image
from torchvision.transforms.functional import normalize
import matplotlib.cm as cm
import torch.nn.functional as F

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model.eval()  
        self.model.apply(lambda m: setattr(m, 'training', False))
        self.target_layer = target_layer
        self.activations = None
        self.gradients = None
        
        def save_activation(module, input, output):
            self.activations = output[0].detach()
            
        def save_gradient(module, grad_input, grad_output):
            self.gradients = grad_output[0].detach()
        
        # FIXED: Use full backward hooks
        self.fh = target_layer.register_forward_hook(save_activation)
        self.bh = target_layer.register_full_backward_hook(save_gradient)
        def __del__(self):
            # Clean up hooks
            self.fh.remove()
            self.bh.remove()

    def generate(self, x, class_idx):
        """
        FIXED VERSION - works with all your models
        """
        x = x.clone().detach().requires_grad_(True)
        
        self.model.zero_grad()
        logits = self.model(x)
        
        # Handle BCEWithLogits output [1,1]
        if logits.shape[1] == 1:
            score = logits[0, 0]
        else:
            score = logits[0, class_idx]
        
        score.backward()
        
        # Get stored activations/gradients from hooks
        activations = self.activations[0]  # [C, H, W]
        gradients = self.gradients[0]      # [C, H, W]
        
        # Global average pool gradients → weights [C]
        weights = torch.mean(gradients, dim=(1, 2), keepdim=True)  # [C, 1, 1]
        
        # Weighted combination → CAM map
        cam = torch.sum(weights * activations, dim=0)  # [H, W]
        cam = F.relu(cam)
        
        # Normalize [0,1]
        if cam.max() > cam.min():
            cam = (cam - cam.min()) / (cam.max() - cam.min())
        
        return cam

def _get_target_layer(model, model_type: str):
    if model_type == "rexnet200_fft":
        # FFT hybrid: spatial.features[-1] → ConvNormAct → .conv
        target = model.spatial.features[-1]
        if hasattr(target, 'conv'):
            return target.conv
        return target  # fallback
        
    elif model_type == "vanilla":
        # Vanilla ReXNet wrapper
        if hasattr(model, 'base') and hasattr(model.base, 'features'):
            target = model.base.features[-1]
        elif hasattr(model, 'features'):
            target = model.features[-1]
        else:
            target = model
            
        # Find ConvNormAct → get its .conv
        if hasattr(target, 'conv'):
            return target.conv
            
        # Fallback: find any Conv2d layer
        for name, module in reversed(list(model.named_modules())):
            if isinstance(module, torch.nn.Conv2d):
                print(f"[GradCAM] Using conv layer: {name}")
                return module
                
    raise ValueError(f"Could not find conv layer in {model_type}")

def _denorm_for_vis(x):
    # ImageNet stats
    mean = torch.tensor([0.485, 0.456, 0.406], device=x.device).view(-1, 1, 1)
    std  = torch.tensor([0.229, 0.224, 0.225], device=x.device).view(-1, 1, 1)
    img = x * std + mean
    return img.clamp(0, 1)

def _overlay_cam_on_image(img, cam, alpha=0.4):
    # Resize CAM to match image size
    cam_resized = F.interpolate(
        cam.unsqueeze(0).unsqueeze(0),  # [1, 1, H_cam, W_cam]
        size=img.shape[-2:],            # [H_img, W_img]
        mode='bilinear', align_corners=False
    ).squeeze()  # [H_img, W_img]

    # Convert to jet colormap
    heatmap = cm.get_cmap("jet")(cam_resized.cpu().numpy())[:, :, :3]  # [H, W, 3]
    heatmap = torch.from_numpy(heatmap).permute(2, 0, 1).to(img.device)  # [3, H, W]
    heatmap = heatmap / (heatmap.max() + 1e-8)  # [0,1]

    # Blend
    overlay = (1 - alpha) * img + alpha * heatmap
    return overlay.clamp(0, 1)

def run_gradcam(model, test_loader, model_type: str, device):
    model_was_training = model.training
    model.train()
    
    out_dir = os.path.join(BASE_DIR, "Plots")
    os.makedirs(out_dir, exist_ok=True)

    real_count = 0
    fake_count = 0
    max_per_class = 4

    with torch.enable_grad():
        for images, labels in test_loader:
            images = images.to(device)
            labels = labels.to(device)

            for i in range(images.size(0)):
                img = images[i:i+1]      
                label = int(labels[i].item())

                if label == 0 and real_count >= max_per_class: continue
                if label == 1 and fake_count >= max_per_class: continue

                # CREATE GRADCAM FIRST
                target_layer = _get_target_layer(model, model_type)
                gradcam = GradCAM(model, target_layer)  # ← NOW gradcam exists

                # USE gradcam.model (eval mode)
                img = img.clone().detach().requires_grad_(True)
                logits = gradcam.model(img)  # ← FIXED: now safe
                probs  = torch.sigmoid(logits)
                pred   = int((probs >= 0.5).item())

                # Generate CAM
                cam = gradcam.generate(img, class_idx=pred)

                # Prepare/save visuals (unchanged)
                img_denorm = _denorm_for_vis(images[i])     
                overlay    = _overlay_cam_on_image(img_denorm, cam)

                true_str = "real" if label == 0 else "ai"
                pred_str = "real" if pred == 0 else "ai"
                idx = real_count if label == 0 else fake_count
                base_name = f"{true_str}_{pred_str}_{idx}"

                save_image(img_denorm, os.path.join(out_dir, f"{base_name}_orig.png"))
                save_image(overlay,    os.path.join(out_dir, f"{base_name}_gradcam.png"))

                if label == 0: real_count += 1
                else: fake_count += 1

                del gradcam  # Clean hooks

                if real_count >= max_per_class and fake_count >= max_per_class:
                    break
            
            if real_count >= max_per_class and fake_count >= max_per_class:
                break

    model.train(model_was_training)
    print(f"[GradCAM] Complete: {real_count} real + {fake_count} AI saved to {out_dir}")