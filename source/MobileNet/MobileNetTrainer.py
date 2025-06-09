import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import models, transforms
from sklearn.model_selection import train_test_split
import pandas as pd
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt

from TrashDataset import TrashDataset
from TrashDataLoader import TrashDataLoader

class MobileNetTrainer:
    def __init__(self, num_classes=6, learning_rate=0.001, device=None):
        """
        MobileNet trainer for trash classification
        
        Args:
            num_classes (int): Number of trash categories
            learning_rate (float): Learning rate for optimizer
            device: torch.device or None (auto-detect)
        """
        self.num_classes = num_classes
        self.learning_rate = learning_rate
        self.device = device if device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Initialize model
        self.model = self._create_model()
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = optim.Adam(self.model.parameters(), lr=self.learning_rate)
        
        # Training history
        self.train_losses = []
        self.train_accuracies = []
        self.val_losses = []
        self.val_accuracies = []
        
        print(f"Using device: {self.device}")
        print(f"Model parameters: {sum(p.numel() for p in self.model.parameters()):,}")
    

    def _create_model(self):
        """Creates and modifies ResNet model for trash classification"""
        # Load pretrained ResNet18
        model = models.mobilenet_v2(pretrained=True)
        
        # Freeze early layers (optional - for faster training)
        # for param in model.parameters():
        #     param.requires_grad = False
        
        # Modify the final layer for our number of classes
        in_features = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(in_features, self.num_classes)
        
        # Move to device
        model = model.to(self.device)
        
        return model
    

    def get_transforms(self):
        """Returns training and validation transforms"""
        train_transform = transforms.Compose([
            transforms.Resize((256, 256)),                                                      # resize all images to 256x256
            transforms.RandomCrop(224),                                                         # take random crop of image
            transforms.RandomHorizontalFlip(p=0.5),                                             # 50% chance to flip horizontally
            transforms.RandomRotation(degrees=15),                                              # randomly rotate image by ± 15 degrees
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),      # randomly modify brightness, contrast, saturation and hue by given value
            transforms.ToTensor(),                                                              # transform data to tensor
            transforms.Normalize(mean=[0.485, 0.456, 0.406],                                    # normalize data so every pixel has a mean close to 0 and std close to 1 which enhances speed of training
                               std=[0.229, 0.224, 0.225])
        ])
        
        val_transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
        
        return train_transform, val_transform
    

    def prepare_data(self, csv_file, test_size=0.2, val_size=0.1):
        """
        Prepares train/validation/test datasets and dataloaders
        
        Args:
            csv_file (str): Path to CSV with dataset info
            test_size (float): Proportion of data for testing
            val_size (float): Proportion of training data for validation
        """
        # Read CSV
        df = pd.read_csv(csv_file)
        
        # Split data
        # after first split train is 80%, test is 20%
        # stratify=df['category'] keeps the same proportion of each category in each split
        # random_state=42 sets seed of random shuffels so its deterministic
        # to make it fully random set it to None
        # divide 80% into train and temp sets
        train_df, temp_df = train_test_split(df, test_size=0.2, stratify=df['category'], random_state=42)
        # divide 10% from temp into validation and test sets
        val_df, test_df = train_test_split(temp_df, test_size=0.5, stratify=temp_df['category'], random_state=42)
        
        # Save splits to csv
        train_df.to_csv('train_split.csv', index=False)
        val_df.to_csv('val_split.csv', index=False)
        test_df.to_csv('test_split.csv', index=False)
        
        # Get transforms
        train_transform, val_transform = self.get_transforms()
        
        # Create datasets
        train_dataset = TrashDataset('train_split.csv', transform=train_transform)
        val_dataset = TrashDataset('val_split.csv', transform=val_transform)
        test_dataset = TrashDataset('test_split.csv', transform=val_transform)
        
        # Create dataloaders
        self.train_loader = TrashDataLoader(
            dataset=train_dataset,
            batch_size=32,
            shuffle=True,
            num_workers=2,
            pin_memory=True if self.device.type == 'cuda' else False
        )
        
        self.val_loader = TrashDataLoader(
            dataset=val_dataset,
            batch_size=32,
            shuffle=False,
            num_workers=2,
            pin_memory=True if self.device.type == 'cuda' else False
        )
        
        self.test_loader = TrashDataLoader(
            dataset=test_dataset,
            batch_size=32,
            shuffle=False,
            num_workers=2,
            pin_memory=True if self.device.type == 'cuda' else False
        )
        
        print(f"Training samples: {len(train_dataset)}")
        print(f"Validation samples: {len(val_dataset)}")
        print(f"Test samples: {len(test_dataset)}")
        
        return self.train_loader, self.val_loader, self.test_loader
    

    def train_epoch(self):
        """Trains model for one epoch"""
        self.model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        for batch_idx, (images, labels) in enumerate(tqdm(self.train_loader, desc="Training")):
            # Move to device
            images, labels = self.train_loader.send_to_device((images, labels), self.device)
            
            # Zero gradients
            self.optimizer.zero_grad()
            
            # Forward pass
            outputs = self.model(images)
            loss = self.criterion(outputs, labels)
            
            # Backward pass
            loss.backward()
            self.optimizer.step()
            
            # Statistics
            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
        
        epoch_loss = running_loss / len(self.train_loader)
        epoch_acc = 100 * correct / total
        
        return epoch_loss, epoch_acc
    

    def validate_epoch(self):
        """Validates model for one epoch"""
        self.model.eval()
        running_loss = 0.0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for images, labels in tqdm(self.val_loader, desc="Validation"):
                # Move to device
                images, labels = self.val_loader.send_to_device((images, labels), self.device)
                
                # Forward pass
                outputs = self.model(images)
                loss = self.criterion(outputs, labels)
                
                # Statistics
                running_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        
        epoch_loss = running_loss / len(self.val_loader)
        epoch_acc = 100 * correct / total
        
        return epoch_loss, epoch_acc
    

    def train(self, num_epochs=10):
        """
        Main training loop
        
        Args:
            num_epochs (int): Number of epochs to train
        """
        print(f"\nStarting training for {num_epochs} epochs...")
        best_val_acc = 0.0
        
        for epoch in range(num_epochs):
            print(f"\nEpoch {epoch+1}/{num_epochs}")
            print("-" * 30)
            
            # Train
            train_loss, train_acc = self.train_epoch()
            self.train_losses.append(train_loss)
            self.train_accuracies.append(train_acc)
            
            # Validate
            val_loss, val_acc = self.validate_epoch()
            self.val_losses.append(val_loss)
            self.val_accuracies.append(val_acc)
            
            print(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%")
            print(f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%")
            
            # Save best model
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                torch.save(self.model.state_dict(), 'best_mobilenet.pth')
                print(f"New best model saved! Validation accuracy: {val_acc:.2f}%")
        
        print(f"\nTraining completed! Best validation accuracy: {best_val_acc:.2f}%")
    

    def test(self):
        """Test the model on test set"""
        # Load best model
        self.model.load_state_dict(torch.load('best_mobilenet.pth'))
        self.model.eval()
        
        correct = 0
        total = 0
        class_correct = [0] * self.num_classes
        class_total = [0] * self.num_classes
        
        with torch.no_grad():
            for images, labels in tqdm(self.test_loader, desc="Testing"):
                images, labels = self.test_loader.send_to_device((images, labels), self.device)
                
                outputs = self.model(images)
                _, predicted = torch.max(outputs, 1)
                
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
                
                # Per-class accuracy
                c = (predicted == labels).squeeze()
                for i in range(labels.size(0)):
                    label = labels[i]
                    class_correct[label] += c[i].item()
                    class_total[label] += 1
        
        test_acc = 100 * correct / total
        print(f"\nTest Accuracy: {test_acc:.2f}%")
        
        # Per-class accuracy
        categories = ['biological', 'glass', 'metal', 'paper', 'plastic', 'trash']
        print("\nPer-class accuracy:")
        for i in range(self.num_classes):
            if class_total[i] > 0:
                acc = 100 * class_correct[i] / class_total[i]
                print(f"{categories[i]}: {acc:.2f}%")
    

    def plot_training_history(self):
        """Plots training history"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
        
        # Loss plot
        ax1.plot(self.train_losses, label='Train Loss')
        ax1.plot(self.val_losses, label='Validation Loss')
        ax1.set_title('Training and Validation Loss')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        ax1.legend()
        
        # Accuracy plot
        ax2.plot(self.train_accuracies, label='Train Accuracy')
        ax2.plot(self.val_accuracies, label='Validation Accuracy')
        ax2.set_title('Training and Validation Accuracy')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Accuracy (%)')
        ax2.legend()
        
        plt.tight_layout()
        plt.savefig('training_history_mobilenet.png')
        plt.show()