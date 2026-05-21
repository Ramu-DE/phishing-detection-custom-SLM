"""
SageMaker Training Script for Qwen2.5-1.5B Phishing Detection
Binary Classification: Safe (0) vs Phishing (1)
"""

import os
import sys
import argparse
import json
import torch
import numpy as np
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding,
)
from peft import (
    LoraConfig,
    get_peft_model,
    TaskType,
)
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    classification_report,
    confusion_matrix,
)
import sagemaker
import mlflow

def parse_args():
    parser = argparse.ArgumentParser()
    
    # Model parameters
    parser.add_argument("--model_id", type=str, default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--num_labels", type=int, default=2)
    parser.add_argument("--max_length", type=int, default=512)
    
    # Training hyperparameters
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--train_batch_size", type=int, default=8)
    parser.add_argument("--eval_batch_size", type=int, default=8)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=4)
    parser.add_argument("--learning_rate", type=float, default=2e-4)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--warmup_ratio", type=float, default=0.03)
    
    # LoRA parameters
    parser.add_argument("--lora_r", type=int, default=16)
    parser.add_argument("--lora_alpha", type=int, default=32)
    parser.add_argument("--lora_dropout", type=float, default=0.05)
    parser.add_argument("--use_rslora", action="store_true")
    parser.add_argument("--use_dora", action="store_true")
    
    # SageMaker specific
    parser.add_argument("--model_dir", type=str, default=os.environ.get("SM_MODEL_DIR", "/opt/ml/model"))
    parser.add_argument("--train_dir", type=str, default=os.environ.get("SM_CHANNEL_TRAINING"))
    parser.add_argument("--validation_dir", type=str, default=os.environ.get("SM_CHANNEL_VALIDATION"))
    parser.add_argument("--test_dir", type=str, default=os.environ.get("SM_CHANNEL_TEST"))
    parser.add_argument("--output_data_dir", type=str, default=os.environ.get("SM_OUTPUT_DATA_DIR", "/opt/ml/output/data"))
    
    return parser.parse_args()


def load_datasets(args):
    """Load train, validation, and test datasets from JSONL files."""
    datasets = {}
    
    for split_name, split_dir in [
        ('train', args.train_dir),
        ('validation', args.validation_dir),
        ('test', args.test_dir)
    ]:
        files = [os.path.join(split_dir, f) for f in os.listdir(split_dir) if f.endswith('.jsonl')]
        datasets[split_name] = load_dataset('json', data_files=files, split='train')
    
    print(f"Loaded datasets:")
    print(f"  Train: {len(datasets['train'])} samples")
    print(f"  Validation: {len(datasets['validation'])} samples")
    print(f"  Test: {len(datasets['test'])} samples")
    
    return datasets


def setup_model_and_tokenizer(args):
    """Initialize model and tokenizer with LoRA configuration."""
    print(f"\nSetting up model: {args.model_id}")
    
    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_id,
        add_prefix_space=True,
        trust_remote_code=True,
    )

    # Qwen2.5 uses <|endoftext|> as pad token
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id
    
    # Load model
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_id,
        num_labels=args.num_labels,
        device_map="auto",
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
    )
    
    model.config.pad_token_id = tokenizer.pad_token_id
    model.config.use_cache = False
    model.config.pretraining_tp = 1
    
    # LoRA configuration
    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type=TaskType.SEQ_CLS,   # Configuring the task as sequence classifier
        inference_mode=False,
        use_rslora=args.use_rslora,
        use_dora=args.use_dora,
    )
    
    # Enable gradient checkpointing and apply LoRA
    model.gradient_checkpointing_enable()
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    
    return model, tokenizer


def preprocess_function(examples, tokenizer, max_length):
    """Tokenize text inputs."""
    tokenized = tokenizer(
        examples['text'],
        truncation=True,
        max_length=max_length,
        padding=False,
    )
    tokenized['labels'] = examples['label']
    return tokenized


def compute_metrics(eval_pred):
    """Calculate security-focused metrics for phishing detection."""
    predictions, labels = eval_pred
    predictions = np.argmax(predictions, axis=1)
    
    return {
        'accuracy': accuracy_score(labels, predictions),
        'balanced_accuracy': balanced_accuracy_score(labels, predictions),
        'precision': precision_score(labels, predictions, average='binary', pos_label=1),
        'recall': recall_score(labels, predictions, average='binary', pos_label=1),
        'f1': f1_score(labels, predictions, average='binary', pos_label=1),
        'f1_macro': f1_score(labels, predictions, average='macro'),
        'f1_weighted': f1_score(labels, predictions, average='weighted'),
    }


def print_training_summary(train_result):
    """Print training completion summary."""
    print("\n" + "="*80)
    print("TRAINING COMPLETED")
    print("="*80)
    print(f"Training time: {train_result.metrics['train_runtime']:.2f}s")
    print(f"Training samples/second: {train_result.metrics['train_samples_per_second']:.2f}")
    print(f"Final training loss: {train_result.metrics['train_loss']:.4f}")


def evaluate_and_save_results(trainer, tokenized_test_dataset, args):
    """Evaluate model on test set, calculate metrics, and save results."""
    print("\n7. Evaluating on test set...")
    
    # Get predictions
    predictions = trainer.predict(tokenized_test_dataset)
    pred_labels = np.argmax(predictions.predictions, axis=1)
    true_labels = predictions.label_ids
    
    # Calculate metrics
    test_results = {
        'eval_accuracy': float(accuracy_score(true_labels, pred_labels)),
        'eval_balanced_accuracy': float(balanced_accuracy_score(true_labels, pred_labels)),
        'eval_precision': float(precision_score(true_labels, pred_labels, average='binary', pos_label=1)),
        'eval_recall': float(recall_score(true_labels, pred_labels, average='binary', pos_label=1)),
        'eval_f1': float(f1_score(true_labels, pred_labels, average='binary', pos_label=1)),
        'eval_f1_macro': float(f1_score(true_labels, pred_labels, average='macro')),
        'eval_f1_weighted': float(f1_score(true_labels, pred_labels, average='weighted')),
    }
    
    # Calculate FPR and FNR using confusion matrix
    tn, fp, fn, tp = confusion_matrix(true_labels, pred_labels).ravel()
    test_results['false_positive_rate'] = float(fp / (fp + tn))
    test_results['false_negative_rate'] = float(fn / (fn + tp))
    
    # Print metrics
    print(f"\n🔒 Security Metrics (Test Set):")
    print(f"  Accuracy: {test_results['eval_accuracy']:.4f}")
    print(f"  Balanced Accuracy: {test_results['eval_balanced_accuracy']:.4f}")
    print(f"  Precision (Dangerous): {test_results['eval_precision']:.4f}")
    print(f"  Recall (Dangerous): {test_results['eval_recall']:.4f}")
    print(f"  F1 Score (Dangerous): {test_results['eval_f1']:.4f}")
    print(f"  F1 (Macro): {test_results['eval_f1_macro']:.4f}")
    print(f"  F1 (Weighted): {test_results['eval_f1_weighted']:.4f}")
    
    print(f"\n⚠️  Error Analysis:")
    print(f"  False Positive Rate: {test_results['false_positive_rate']:.4f} (Safe flagged as Dangerous)")
    print(f"  False Negative Rate: {test_results['false_negative_rate']:.4f} (Dangerous missed)")
    
    # Log to MLflow
    mlflow.log_metrics(test_results)
    
    # Save results
    with open(os.path.join(args.output_data_dir, 'test_results.json'), 'w') as f:
        json.dump(test_results, f, indent=2)
    
    # Save classification report
    report = classification_report(
        true_labels,
        pred_labels,
        target_names=['Safe', 'Phishing'],
        digits=4
    )
    
    with open(os.path.join(args.output_data_dir, 'classification_report.txt'), 'w') as f:
        f.write(report)
    
    print(f"\n📊 Classification Report:\n{report}")
    
    return test_results


def save_models(model, tokenizer, model_dir):
    """Save merged model only."""
    print("\n8. Saving merged model...")
    
    try:
        merged_model = model.merge_and_unload()
        merged_model.save_pretrained(model_dir, safe_serialization=True)
        tokenizer.save_pretrained(model_dir)
        
        print(f"✅ Merged model saved to: {model_dir}")
        print(f"   Files: model.safetensors, config.json, tokenizer files")
        
        return model_dir
    except Exception as e:
        print(f"⚠️  Could not merge adapters: {e}")
        raise


def main():
    args = parse_args()
    
    print("="*80)
    print("LLAMA-3.2-1B PHISHING DETECTION - SAGEMAKER TRAINING")
    print("="*80)
    print(f"Task: Binary Classification (Safe vs Dangerous)")

    # Start MLflow run
    run_name = sagemaker.utils.name_from_base(f"phishing-{args.model_id.split('/')[-1]}-lr{args.learning_rate}-r{args.lora_r}")
    mlflow.start_run(run_name=run_name)
    
    # Load datasets
    print("\n1. Loading datasets...")
    datasets = load_datasets(args)
    
    # Setup model and tokenizer
    print("\n2. Setting up model and tokenizer...")
    model, tokenizer = setup_model_and_tokenizer(args)
    
    # Tokenize datasets (removes 'text' column, keeps only tokenized inputs and 'label')
    print("\n3. Tokenizing datasets...")
    tokenized_datasets = {
        split: datasets[split].map(
            lambda x: preprocess_function(x, tokenizer, args.max_length),
            batched=True,
            remove_columns=['text'],
            desc=f"Tokenizing {split}"
        )
        for split in datasets.keys()
    }
    
    # Data collator
    data_collator = DataCollatorWithPadding(tokenizer=tokenizer, padding=True)
    
    # Training arguments
    print("\n4. Setting up training arguments...")
    training_args = TrainingArguments(
        # Output
        output_dir=args.model_dir,
        
        # Training schedule
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.train_batch_size,
        per_device_eval_batch_size=args.eval_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        
        # Optimization
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        optim="adamw_torch_fused",
        adam_beta1=0.9,
        adam_beta2=0.999,
        
        # Learning rate schedule
        lr_scheduler_type="cosine",
        warmup_ratio=args.warmup_ratio,
        
        # Evaluation
        eval_strategy="steps",
        eval_steps=50,
        load_best_model_at_end=True,
        metric_for_best_model="eval_f1",
        
        # Logging
        logging_dir=f"{args.model_dir}/logs",
        logging_steps=10,
        logging_first_step=True,
        
        # Performance
        fp16=False,
        bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        
        # Reproducibility
        seed=42,
        data_seed=42,
    )
    
    # Create Trainer
    print("\n5. Creating Trainer...")
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_datasets['train'],
        eval_dataset=tokenized_datasets['validation'],
        processing_class=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
    )
    
    # Train
    print("\n6. Starting training...")
    print("="*80)
    train_result = trainer.train()
    print_training_summary(train_result)
    
    # Evaluate and save results
    test_results = evaluate_and_save_results(trainer, tokenized_datasets['test'], args)
    
    # Save models
    merged_model_dir = save_models(model, tokenizer, args.model_dir)
    
    # Final summary
    print(f"\n📁 Model Artifacts:")
    print(f"   Merged model: {args.model_dir}/")

    mlflow.end_run()
    
    print("\n" + "="*80)
    print("🎉 TRAINING JOB COMPLETED SUCCESSFULLY")
    print("="*80)


if __name__ == "__main__":
    main()
