#!/bin/bash
# Quick start script for prompt augmentation

echo "🚀 QwenIllustrious Prompt Augmentation Tool"
echo "==========================================="

# Check if we're in the right directory
if [ ! -f "augment_prompts.py" ]; then
    echo "❌ Please run this script from the prompt_augmentation directory"
    exit 1
fi

# Check if CSV file exists
if [ ! -f "../../civitai_image.csv" ]; then
    echo "❌ civitai_image.csv not found in expected location"
    echo "Please ensure the CSV file is at: ../../civitai_image.csv"
    exit 1
fi

echo "📋 Available options:"
echo "1. Run test (generate 2 prompts to verify setup)"
echo "2. Generate 1,000 prompts (quick run)"
echo "3. Generate 10,000 prompts (full run)"
echo "4. Resume/continue existing generation"
echo "5. Custom parameters"
echo ""

read -p "Choose option (1-5): " choice

case $choice in
    1)
        echo "🧪 Running test..."
        python test_augmentation.py
        ;;
    2)
        echo "🔄 Generating 1,000 prompts..."
        python augment_prompts.py --target_count 1000 --output prompts_1k.jsonl
        ;;
    3)
        echo "🔄 Generating 10,000 prompts (this will take a while)..."
        python augment_prompts.py --target_count 10000 --output prompts_10k.jsonl
        ;;
    4)
        echo "🔄 Resuming/continuing existing generation..."
        echo "Available output files:"
        ls -la *.jsonl 2>/dev/null || echo "No existing .jsonl files found"
        echo ""
        read -p "Enter output filename to continue (e.g., prompts_10k.jsonl): " resume_file
        read -p "Target count (default 10000): " target
        target=${target:-10000}
        
        echo "🔄 Continuing generation to reach $target prompts in $resume_file..."
        python augment_prompts.py --target_count $target --output "$resume_file"
        ;;
    5)
        echo "Enter custom parameters:"
        read -p "Target count (default 1000): " target
        read -p "Multi-character probability (default 0.4): " prob
        read -p "Save every N prompts (default 10): " save_every
        read -p "Output filename (default custom_prompts.jsonl): " output
        
        target=${target:-1000}
        prob=${prob:-0.4}
        save_every=${save_every:-10}
        output=${output:-custom_prompts.jsonl}
        
        echo "🔄 Generating $target prompts with multi-char prob $prob, saving every $save_every..."
        python augment_prompts.py --target_count $target --multi_char_prob $prob --save_every $save_every --output $output
        ;;
    *)
        echo "❌ Invalid option"
        exit 1
        ;;
esac

echo "✅ Done! Check the output files in this directory."
