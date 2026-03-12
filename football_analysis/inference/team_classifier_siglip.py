import torch
from transformers import AutoProcessor, SiglipVisionModel
import numpy as np
import supervision as sv
from sklearn.cluster import KMeans
import umap
from typing import List
from more_itertools import chunked
from tqdm import tqdm

class SigLIPTeamClassifier:
    def __init__(self, device: str = None, batch_size: int = 32):
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.batch_size = batch_size
        self.model_path = 'google/siglip-base-patch16-224'
        self.model = SiglipVisionModel.from_pretrained(self.model_path).to(self.device)
        self.processor = AutoProcessor.from_pretrained(self.model_path)
        self.reducer = umap.UMAP(n_components=3)
        self.clustering_model = KMeans(n_clusters=2)

    def extract_embeddings(self, crops: List[np.ndarray]) -> np.ndarray:
        crops = [sv.cv2_to_pillow(crop) for crop in crops]
        batches = chunked(crops, self.batch_size)
        data = []
        with torch.no_grad():
            for batch in tqdm(batches, desc='Embedding extraction'):
                inputs = self.processor(images=batch, return_tensors="pt").to(self.device)
                outputs = self.model(**inputs)
                embeddings = torch.mean(outputs.last_hidden_state, dim=1).cpu().numpy()
                data.append(embeddings)
        return np.concatenate(data)

    def fit(self, crops: List[np.ndarray]):
        if len(crops) < 2:
            return
        embeddings = self.extract_embeddings(crops)
        projections = self.reducer.fit_transform(embeddings)
        self.clustering_model.fit(projections)

    def predict(self, crops: List[np.ndarray]) -> np.ndarray:
        if not crops:
            return np.array([])
        embeddings = self.extract_embeddings(crops)
        projections = self.reducer.transform(embeddings)
        return self.clustering_model.predict(projections)
