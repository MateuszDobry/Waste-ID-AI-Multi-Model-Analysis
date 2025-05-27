"""
Main training script for trash classification using ResNet
"""

import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import argparse
from TrashDatasetCreator import TrashDatasetCreator
from ResNet.ResNetTrainer import ResNetTrainer

def main():
    parser = argparse.ArgumentParser(description='Train ResNet for trash classification')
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
    
    # Step 2: Initialize trainer
    print("\n🤖 Step 2: Initializing ResNet trainer...")
    trainer = ResNetTrainer(
        num_classes=6,
        learning_rate=args.learning_rate
    )
    
    # Step 3: Prepare data
    print("\n📊 Step 3: Preparing train/validation/test splits...")
    try:
        train_loader, val_loader, test_loader = trainer.prepare_data(args.csv_file)
        
        # Display batch info
        print("\nDataLoader Information:")
        info = train_loader.get_batch_info()
        for key, value in info.items():
            print(f"  {key}: {value}")
        
    except Exception as e:
        print(f"❌ Error preparing data: {e}")
        return
    
    # Step 4: Train model
    print("\n🚀 Step 4: Starting training...")
    try:
        trainer.train(num_epochs=args.epochs)
    except KeyboardInterrupt:
        print("\n⏹️  Training interrupted by user")
        return
    except Exception as e:
        print(f"❌ Training error: {e}")
        return
    
    # Step 5: Test model
    print("\n🧪 Step 5: Testing model...")
    try:
        trainer.test()
    except Exception as e:
        print(f"❌ Testing error: {e}")
        return
    
    # Step 6: Plot results
    print("\n📈 Step 6: Generating training plots...")
    try:
        trainer.plot_training_history()
        print("✅ Training plots saved as 'training_history.png'")
    except Exception as e:
        print(f"⚠️  Could not generate plots: {e}")
    
    print("\n🎉 Training pipeline completed successfully!")
    print("\nGenerated files:")
    print("  - best_trash_model.pth (best model weights)")
    print("  - train_split.csv, val_split.csv, test_split.csv (data splits)")
    print("  - training_history.png (training plots)")
    

if __name__ == "__main__":
    # Example usage without command line arguments (for testing)
    if len(os.sys.argv) == 1:
        print("Example usage:")
        print("python main.py --images_folder /path/to/images --epochs 20")
        print("\nFor quick test, set your images folder path below:")
        
        # Uncomment and modify this line with your actual path:
        # main_with_args("/path/to/your/images/folder")
    else:
        main()

def main_with_args(images_folder, epochs=10, learning_rate=0.001):
    """Helper function for running without command line args"""
    print("🗑️  Trash Classification Training Pipeline")
    print("=" * 50)
    
    # Step 1: Create dataset CSV
    print("\n📁 Step 1: Creating dataset CSV...")
    creator = TrashDatasetCreator(
        folder_path=images_folder,
        output_csv_path='trash_dataset.csv'
    )
    
    df = creator.create_dataset_csv()
    
    # Step 2: Initialize trainer
    print("\n🤖 Step 2: Initializing ResNet trainer...")
    trainer = ResNetTrainer(num_classes=6, learning_rate=learning_rate)
    
    # Step 3: Prepare data
    print("\n📊 Step 3: Preparing data...")
    trainer.prepare_data('trash_dataset.csv')
    
    # Step 4: Train
    print("\n🚀 Step 4: Training...")
    trainer.train(num_epochs=epochs)
    
    # Step 5: Test
    print("\n🧪 Step 5: Testing...")
    trainer.test()
    
    # Step 6: Plot
    print("\n📈 Step 6: Plotting...")
    trainer.plot_training_history()
    
    print("\n🎉 Done!")