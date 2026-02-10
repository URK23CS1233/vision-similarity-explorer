"""
Vision Similarity Explorer
A production-ready AI application for measuring semantic similarity between images
using OpenAI CLIP model.
"""

import gradio as gr
import torch
from transformers import CLIPProcessor, CLIPModel
from PIL import Image
import numpy as np
from typing import Tuple, Optional

# Initialize model and processor globally
MODEL_NAME = "openai/clip-vit-base-patch32"
model = None
processor = None


def load_model():
    """Load CLIP model and processor"""
    global model, processor
    try:
        model = CLIPModel.from_pretrained(MODEL_NAME)
        processor = CLIPProcessor.from_pretrained(MODEL_NAME)
        model.eval()
        return True
    except Exception as e:
        print(f"Error loading model: {e}")
        return False


def get_image_embedding(image: Image.Image) -> torch.Tensor:
    """
    Generate embedding for a single image
    
    Args:
        image: PIL Image object
        
    Returns:
        Normalized embedding tensor
    """
    inputs = processor(images=image, return_tensors="pt")
    with torch.no_grad():
        image_features = model.get_image_features(**inputs)
    # Normalize embeddings
    image_features = image_features / image_features.norm(dim=-1, keepdim=True)
    return image_features


def calculate_similarity(image1: Optional[Image.Image], image2: Optional[Image.Image]) -> Tuple[str, str, str]:
    """
    Calculate cosine similarity between two images
    
    Args:
        image1: First PIL Image
        image2: Second PIL Image
        
    Returns:
        Tuple of (similarity_score, interpretation, color_code)
    """
    # Validation
    if image1 is None or image2 is None:
        return "⚠️ Please upload both images", "", "#gray"
    
    try:
        # Convert to RGB if needed
        if image1.mode != 'RGB':
            image1 = image1.convert('RGB')
        if image2.mode != 'RGB':
            image2 = image2.convert('RGB')
        
        # Get embeddings
        embedding1 = get_image_embedding(image1)
        embedding2 = get_image_embedding(image2)
        
        # Calculate cosine similarity
        similarity = torch.nn.functional.cosine_similarity(embedding1, embedding2)
        similarity_score = similarity.item()
        
        # Convert to percentage
        similarity_percent = (similarity_score + 1) / 2 * 100
        
        # Interpretation
        if similarity_percent < 40:
            interpretation = "🔴 Not Related"
            description = "These images have very different semantic content."
            color = "#ef4444"
        elif similarity_percent < 70:
            interpretation = "🟡 Somewhat Similar"
            description = "These images share some common elements or themes."
            color = "#f59e0b"
        else:
            interpretation = "🟢 Highly Similar"
            description = "These images are semantically very similar."
            color = "#10b981"
        
        result = f"""
        <div style="text-align: center; padding: 20px;">
            <h2 style="color: {color}; margin-bottom: 10px;">Similarity Score: {similarity_percent:.1f}%</h2>
            <h3 style="margin-bottom: 10px;">{interpretation}</h3>
            <p style="color: #666; font-size: 16px;">{description}</p>
        </div>
        """
        
        return result, similarity_percent / 100, color
        
    except Exception as e:
        return f"❌ Error processing images: {str(e)}", 0, "#gray"


def create_interface():
    """Create and configure Gradio interface"""
    
    # Custom CSS for premium look
    custom_css = """
    .gradio-container {
        font-family: 'Inter', sans-serif;
        max-width: 1200px !important;
        margin: auto;
    }
    .header {
        text-align: center;
        padding: 40px 20px;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        border-radius: 20px;
        margin-bottom: 30px;
        color: white;
    }
    .upload-box {
        border: 2px dashed #cbd5e1;
        border-radius: 16px;
        padding: 20px;
        transition: all 0.3s ease;
    }
    .upload-box:hover {
        border-color: #667eea;
        background: #f8fafc;
    }
    .result-box {
        background: white;
        border-radius: 16px;
        padding: 30px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        margin-top: 20px;
    }
    .footer {
        text-align: center;
        padding: 20px;
        color: #64748b;
        font-size: 14px;
    }
    """
    
    with gr.Blocks(css=custom_css, theme=gr.themes.Soft()) as demo:
        # Header
        gr.HTML("""
        <div class="header">
            <h1 style="font-size: 48px; margin-bottom: 10px;">🧠 Vision Similarity Explorer</h1>
            <p style="font-size: 20px; opacity: 0.95;">Understand how AI sees images</p>
        </div>
        """)
        
        # Main content
        with gr.Row():
            with gr.Column(scale=1):
                gr.Markdown("### 📸 Upload First Image")
                image1 = gr.Image(
                    type="pil",
                    label="Image 1",
                    elem_classes="upload-box"
                )
            
            with gr.Column(scale=1):
                gr.Markdown("### 📸 Upload Second Image")
                image2 = gr.Image(
                    type="pil",
                    label="Image 2",
                    elem_classes="upload-box"
                )
        
        # Action buttons
        with gr.Row():
            compare_btn = gr.Button(
                "🔍 Compare Images",
                variant="primary",
                size="lg",
                scale=2
            )
            clear_btn = gr.Button(
                "🗑️ Clear",
                variant="secondary",
                size="lg",
                scale=1
            )
        
        # Results section
        gr.Markdown("### 📊 Results")
        with gr.Column(elem_classes="result-box"):
            result_html = gr.HTML()
            similarity_slider = gr.Slider(
                minimum=0,
                maximum=1,
                value=0,
                label="Similarity Score",
                interactive=False,
                elem_id="similarity-gauge"
            )
        
        # Info section
        with gr.Accordion("ℹ️ How It Works", open=False):
            gr.Markdown("""
            This application uses **OpenAI's CLIP** (Contrastive Language-Image Pre-training) model to understand images.
            
            **The Process:**
            1. Each image is converted into a high-dimensional embedding vector
            2. These vectors capture the semantic meaning of the images
            3. Cosine similarity measures how close these vectors are in the embedding space
            4. The score is normalized to a 0-100% scale
            
            **Use Cases:**
            - Find duplicate or similar images in large collections
            - Content-based image retrieval
            - Quality control in image datasets
            - Visual search applications
            """)
        
        # Examples
        gr.Markdown("### 💡 Try These Examples")
        gr.Examples(
            examples=[
                ["https://images.unsplash.com/photo-1543466835-00a7907e9de1", "https://images.unsplash.com/photo-1552053831-71594a27632d"],
            ],
            inputs=[image1, image2],
            label="Example Image Pairs"
        )
        
        # Footer
        gr.HTML("""
        <div class="footer">
            <p>Built with ❤️ using Gradio and OpenAI CLIP | Ready for HuggingFace Spaces deployment</p>
        </div>
        """)
        
        # Event handlers
        def compare_images(img1, img2):
            result, score, color = calculate_similarity(img1, img2)
            return result, score
        
        compare_btn.click(
            fn=compare_images,
            inputs=[image1, image2],
            outputs=[result_html, similarity_slider]
        )
        
        clear_btn.click(
            fn=lambda: (None, None, "", 0),
            inputs=[],
            outputs=[image1, image2, result_html, similarity_slider]
        )
    
    return demo


if __name__ == "__main__":
    print("🚀 Loading CLIP model...")
    if load_model():
        print("✅ Model loaded successfully!")
        print("🌐 Launching application...")
        demo = create_interface()
        demo.launch(
            server_name="0.0.0.0",
            server_port=7860,
            share=False
        )
    else:
        print("❌ Failed to load model. Please check your internet connection and try again.")
