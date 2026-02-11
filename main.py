import os
import sys
import time
import subprocess

def print_header():
    print("="*70)
    print("🏥 MEDICAL BILL FRAUD DETECTION SYSTEM")
    print("   Runner Script")
    print("="*70)

def run_step(step_name, command):
    print(f"\n🚀 Running: {step_name}...")
    print(f"   Command: {command}")
    print("-" * 50)
    
    try:
        # Run the command and wait for it to complete
        subprocess.run(command, shell=True, check=True)
        print(f"\n✅ {step_name} Completed Successfully!")
        return True
    except subprocess.CalledProcessError:
        print(f"\n❌ {step_name} Failed!")
        return False

def show_menu():
    print("\nSelect an action:")
    print("1. 📊 Generate Synthetic Dataset (part1_dataset_generation.py)")
    print("2. 🧠 Train AI Models (part2_model_training.py)")
    print("3. 🌐 Start Flask API Backend (part4_flask_backend.py)")
    print("4. ✅ Run All Steps (1 -> 2 -> 3)")
    print("0. ❌ Exit")
    
    choice = input("\nEnter choice (0-4): ").strip()
    return choice

def main():
    print_header()
    
    while True:
        choice = show_menu()
        
        if choice == '0':
            print("\nExiting. Goodbye! 👋")
            break
            
        elif choice == '1':
            run_step("Dataset Generation", "python part1_dataset_generation.py")
            
        elif choice == '2':
            run_step("Model Training", "python part2_model_training.py")
            
        elif choice == '3':
            print("\nStarting API Server... (Press Ctrl+C to stop)")
            time.sleep(1)
            run_step("Flask API", "python part4_flask_backend.py")
            
        elif choice == '4':
            if run_step("Dataset Generation", "python part1_dataset_generation.py"):
                if run_step("Model Training", "python part2_model_training.py"):
                    print("\nStarting API Server... (Press Ctrl+C to stop)")
                    time.sleep(1)
                    run_step("Flask API", "python part4_flask_backend.py")
        
        else:
            print("\n❌ Invalid choice. Please try again.")
        
        input("\nPress Enter to continue...")
        print_header()

if __name__ == "__main__":
    main()