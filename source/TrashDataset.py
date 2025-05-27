import pandas as pd
from torch.utils.data import Dataset
from PIL import Image

class TrashDataset(Dataset):
    """
    Custom PyTorch Dataset class for trash classification
    """
    def __init__(self, csv_file, transform=None):
        """
        Args:
            csv_file (str): Path to CSV file with data
            transform (callable, optional): Transformations to apply to images
        """
        self.data = pd.read_csv(csv_file)
        self.transform = transform
        

    def __len__(self):
        return len(self.data)
    

    def __getitem__(self, idx):
        # Load image
        img_path = self.data.iloc[idx]['filepath']
        image = Image.open(img_path).convert('RGB')
        
        # Apply transformations if any
        if self.transform:
            image = self.transform(image)
            
        # Get label
        label = self.data.iloc[idx]['label']
        
        return image, label
    
    
    def get_categories(self):
        """Returns list of unique categories"""
        return self.data['category'].unique().tolist()