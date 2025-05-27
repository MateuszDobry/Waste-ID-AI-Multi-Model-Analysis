import os
import pandas as pd
from pathlib import Path

class TrashDatasetCreator:
    def __init__(self, folder_path, output_csv_path='trash_dataset.csv'):
        """
        Creates dataset from a single folder containing all images.
        
        Args:
            folder_path (str): Path to folder with images
            output_csv_path (str): Path to output CSV file
        """
        self.folder_path = folder_path
        self.output_csv_path = output_csv_path
        self.categories = ['biological', 'glass', 'metal', 'paper', 'plastic', 'trash']
        

    def extract_category_from_filename(self, filename):
        """
        Extracts category from filename.
        
        Args:
            filename (str): Filename
            
        Returns:
            str: Category or None if not found
        """
        filename_lower = filename.lower()
        
        # Special cardboard case - check first
        if 'cardboard' in filename_lower:
            return 'paper'
        
        # Standard categories
        for category in self.categories:
            if category in filename_lower:
                return category
                
        return None
    
    
    def create_dataset_csv(self):
        """
        Creates CSV file with dataset information.
        
        Returns:
            pd.DataFrame: DataFrame with data
        """
        data = []
        valid_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp'}
        
        # Check if folder exists
        if not os.path.exists(self.folder_path):
            raise FileNotFoundError(f"Folder {self.folder_path} does not exist!")
        
        # Go through all files in folder
        for filename in os.listdir(self.folder_path):
            file_path = os.path.join(self.folder_path, filename)
            
            # Check if it's an image file
            if os.path.isfile(file_path) and Path(filename).suffix.lower() in valid_extensions:
                category = self.extract_category_from_filename(filename)
                
                if category:
                    data.append({
                        'filename': filename,
                        'filepath': file_path,
                        'category': category,
                        'label': self.categories.index(category)  # Numerical label
                    })
                else:
                    print(f"Cannot determine category for file: {filename}")
        
        # Create DataFrame
        df = pd.DataFrame(data)
        
        # Save to CSV
        df.to_csv(self.output_csv_path, index=False)
        
        # Display statistics
        print(f"\nDataset created: {self.output_csv_path}")
        print(f"Total number of images: {len(df)}")
        print("\nCategory distribution:")
        print(df['category'].value_counts())
        
        return df