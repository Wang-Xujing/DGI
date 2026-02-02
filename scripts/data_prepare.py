import argparse
import sys
import os

sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from dgi_gr.data.dataset import AOLDataProcessor

def main():
    parser = argparse.ArgumentParser()
    
    parser.add_argument(
        "--raw_data_dir", 
        type=str, 
        default="./data_raw", 
    )
    parser.add_argument(
        "--output_dir", 
        type=str, 
        default="./data", 
    )
    parser.add_argument(
        "--train_ratio", 
        type=float, 
        default=0.8
    )

    args = parser.parse_args()
    required_files = ['data.csv', 'query.csv', 'doc.csv']
    missing_files = [f for f in required_files if not os.path.exists(os.path.join(args.raw_data_dir, f))]
    
    if missing_files:
        print(f"Error: missing_files: {missing_files}")
        return
    processor = AOLDataProcessor()
    processor.process_and_save(
        raw_data_dir=args.raw_data_dir,
        output_dir=args.output_dir,
        train_ratio=args.train_ratio
    )

if __name__ == "__main__":
    main()