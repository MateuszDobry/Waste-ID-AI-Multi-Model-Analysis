import torch
from torch.utils.data import DataLoader

class TrashDataLoader(DataLoader):
    """
    Custom DataLoader for trash classification that inherits from PyTorch DataLoader
    """
    def __init__(
        self,
        dataset,
        batch_size=32,
        shuffle=True,
        num_workers=0,
        pin_memory=False,
        **kwargs
    ):
        """
        Args:
            dataset (TrashDataset): The dataset to load from
            batch_size (int): Number of samples per batch
            shuffle (bool): Whether to shuffle data
            num_workers (int): Number of subprocesses for data loading
            pin_memory (bool): If True, tensors are copied into CUDA pinned memory
            **kwargs: Additional arguments for DataLoader
        """
        # Compute dataset-specific attributes before initializing DataLoader
        self.num_classes = len(dataset.get_categories())
        self.categories = dataset.get_categories()

        super(TrashDataLoader, self).__init__(
            dataset=dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
            pin_memory=pin_memory,
            **kwargs
        )


    def get_batch_info(self):
        """Returns information about batches"""
        return {
            'total_samples': len(self.dataset),
            'batch_size': self.batch_size,
            'num_batches': len(self),
            'num_classes': self.num_classes,
            'categories': self.categories
        }
    

    def send_to_device(self, batch, device):
        """
        Sends a batch to specified device (CPU/GPU)
        
        Args:
            batch: Tuple of (images, labels)
            device: torch.device or string ('cuda', 'cpu')
            
        Returns:
            Tuple of (images, labels) on specified device
        """
        images, labels = batch
        return images.to(device), labels.to(device)
    
    
    def get_sample_batch(self):
        """Returns a sample batch for testing"""
        for batch in self:
            return batch
