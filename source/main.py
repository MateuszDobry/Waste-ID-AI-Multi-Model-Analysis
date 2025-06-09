"""
Main training script for trash classification using ResNet and MobileNet
"""

import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import argparse
from TrashDatasetCreator import TrashDatasetCreator
from ResNet.ResNetTrainer import ResNetTrainer
from MobileNet.MobileNetTrainer import MobileNetTrainer

def main():
    parser = argparse.ArgumentParser(description='Train ResNet and MobileNet for trash classification')
    parser.add_argument('--images_folder', type=str, required=True, 
                       help='Path to folder containing all images')
    parser.add_argument('--epochs', type=int, default=20,
                       help='Number of training epochs (default: 20)')
    parser.add_argument('--learning_rate', type=float, default=0.001,
                       help='Learning rate (default: 0.001)')
    parser.add_argument('--batch_size', type=int, default=32,
                       help='Batch size (default: 32)')
    parser.add_argument('--csv_file', type=str, default='trash_dataset.csv',
                       help='CSV file name (default: trash_dataset.csv)')
    
    args = parser.parse_args()
    
    print("🗑️  Trash Classification Training Pipeline")
    print("=" * 50)
    
    # Step 1: Create dataset CSV
    print("\n📁 Step 1: Creating dataset CSV...")
    creator = TrashDatasetCreator(
        folder_path=args.images_folder,
        output_csv_path=args.csv_file
    )
    
    try:
        df = creator.create_dataset_csv()
        if len(df) == 0:
            print("❌ No images found! Check your folder path and image filenames.")
            return
    except FileNotFoundError as e:
        print(f"❌ Error: {e}")
        return
    
    # RESNET TRAINING
    print("\n" + "="*60)
    print("🤖 STARTING RESNET TRAINING")
    print("="*60)
    
    # Step 2: Initialize ResNet trainer
    print("\n🤖 Step 2: Initializing ResNet trainer...")
    resnet_trainer = ResNetTrainer(
        num_classes=6,
        learning_rate=args.learning_rate
    )
    
    # Step 3: Prepare data for ResNet
    print("\n📊 Step 3: Preparing train/validation/test splits for ResNet...")
    try:
        train_loader, val_loader, test_loader = resnet_trainer.prepare_data(args.csv_file)
        
        # Display batch info
        print("\nResNet DataLoader Information:")
        info = train_loader.get_batch_info()
        for key, value in info.items():
            print(f"  {key}: {value}")
        
    except Exception as e:
        print(f"❌ Error preparing data for ResNet: {e}")
        return
    
    # Step 4: Train ResNet model
    print("\n🚀 Step 4: Starting ResNet training...")
    try:
        resnet_trainer.train(num_epochs=args.epochs)
    except KeyboardInterrupt:
        print("\n⏹️  ResNet training interrupted by user")
        return
    except Exception as e:
        print(f"❌ ResNet training error: {e}")
        return
    
    # Step 5: Test ResNet model
    print("\n🧪 Step 5: Testing ResNet model...")
    try:
        resnet_trainer.test()
    except Exception as e:
        print(f"❌ ResNet testing error: {e}")
        return
    
    # Step 6: Plot ResNet results
    print("\n📈 Step 6: Generating ResNet training plots...")
    try:
        resnet_trainer.plot_training_history()
        print("✅ ResNet training plots saved as 'training_history.png'")
    except Exception as e:
        print(f"⚠️  Could not generate ResNet plots: {e}")
    
    print("\n🎉 ResNet training completed successfully!")
    
    # MOBILENET TRAINING
    print("\n" + "="*60)
    print("📱 STARTING MOBILENET TRAINING")
    print("="*60)
    
    # Step 7: Initialize MobileNet trainer
    print("\n📱 Step 7: Initializing MobileNet trainer...")
    mobilenet_trainer = MobileNetTrainer(
        num_classes=6,
        learning_rate=args.learning_rate
    )
    
    # Step 8: Prepare data for MobileNet
    print("\n📊 Step 8: Preparing train/validation/test splits for MobileNet...")
    try:
        train_loader_mobile, val_loader_mobile, test_loader_mobile = mobilenet_trainer.prepare_data(args.csv_file)
        
        # Display batch info
        print("\nMobileNet DataLoader Information:")
        info = train_loader_mobile.get_batch_info()
        for key, value in info.items():
            print(f"  {key}: {value}")
        
    except Exception as e:
        print(f"❌ Error preparing data for MobileNet: {e}")
        return
    
    # Step 9: Train MobileNet model
    print("\n🚀 Step 9: Starting MobileNet training...")
    try:
        mobilenet_trainer.train(num_epochs=args.epochs)
    except KeyboardInterrupt:
        print("\n⏹️  MobileNet training interrupted by user")
        return
    except Exception as e:
        print(f"❌ MobileNet training error: {e}")
        return
    
    # Step 10: Test MobileNet model
    print("\n🧪 Step 10: Testing MobileNet model...")
    try:
        mobilenet_trainer.test()
    except Exception as e:
        print(f"❌ MobileNet testing error: {e}")
        return
    
    # Step 11: Plot MobileNet results
    print("\n📈 Step 11: Generating MobileNet training plots...")
    try:
        mobilenet_trainer.plot_training_history()
        print("✅ MobileNet training plots saved")
    except Exception as e:
        print(f"⚠️  Could not generate MobileNet plots: {e}")
    
    print("\n🎉 MobileNet training completed successfully!")
    
    # Final summary
    print("\n" + "="*60)
    print("🏁 TRAINING PIPELINE COMPLETED")
    print("="*60)
    print("\nGenerated files:")
    print("  ResNet:")
    print("    - best_resnet.pth (ResNet model weights)")
    print("    - training_history.png (ResNet training plots)")
    print("  MobileNet:")
    print("    - best_mobilenet.pth (MobileNet model weights)")  
    print("    - mobilenet_training_history.png (MobileNet training plots)")
    print("  Data splits:")
    print("    - train_split.csv, val_split.csv, test_split.csv")
    

if __name__ == "__main__":
    # Example usage without command line arguments (for testing)
    if len(os.sys.argv) == 1:
        print("Example usage:")
        print("python main.py --images_folder /path/to/images --epochs 20")
    else:
        main()