"""
Fine-Tune LM on APPS train split
"""
# import wandb
import argparse, os, math, sys, math
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.dirname(SCRIPT_DIR))

os.environ["WANDB_DISABLED"] = "true"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:1024"
# os.environ["CUDA_DEVICE_ORDER"] = "FASTEST_FIRST"

from dataset_loading import *
from apps_dataset import *
from conala_dataset import *
from transformers import (AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments, logging, set_seed, TrainerCallback)
# logger = logging.getLogger(__name__)


class SaveBestModelCallback(TrainerCallback):
    def __init__(self, trainer, eval_steps, output_dir):
        self.output_dir = output_dir
        self.trainer = trainer
        self.eval_steps = eval_steps
        self.best_loss = float("inf")
        self.saved_models_dir = []

    def on_step_end(self, args, state, control, model, tokenizer, **kwargs):
        if state.global_step % self.eval_steps == 0:
            evaluation_results = self.trainer.evaluate()
            eval_loss = evaluation_results["eval_loss"]

            if eval_loss < self.best_loss:
                model.save_pretrained(self.output_dir)
                tokenizer.save_pretrained(self.output_dir)
                self.best_loss = eval_loss

                # if "wandb" in args.report_to:
                #     wandb.run.summary["best_evaluation_loss"] = eval_loss


def get_args():
    parser = argparse.ArgumentParser()
    # parser.add_argument("--model_ckpt", type=str, default="codeparrot/codeparrot-small")
    parser.add_argument("--model_ckpt", type=str, default="Salesforce/codegen-350M-mono")
    parser.add_argument("--dataset", type=str, default="conala")
    parser.add_argument("--test_inclusion", type=bool, default=False)

    parser.add_argument("--ratio_samples_per_eval_step", type=float, default=0.2,
                        help="The percentage of samples seen between each model evaluation step.")
    parser.add_argument("--max_length", type=int, default=1024)
    # parser.add_argument("--num_epochs", type=int, default=10)
    parser.add_argument("--num_epochs", type=int, default=5)
    parser.add_argument("--max_steps", type=int, default=-1)
    # parser.add_argument("--batch_size", type=int, default=8)
    # parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--batch_size", type=int, default=2)
    # parser.add_argument("--gradient_accumulation_steps", type=int, default=8)
    # parser.add_argument("--gradient_accumulation_steps", type=int, default=2)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=4)
    parser.add_argument("--optim", type=str, default='adamw_torch')


    parser.add_argument("--learning_rate", type=float, default=5e-5)
    parser.add_argument("--lr_scheduler_type", type=str, default="cosine")
    # parser.add_argument("--num_warmup_steps", type=int, default=100)
    parser.add_argument("--num_warmup_steps", type=int, default=500)
    # parser.add_argument("--weight_decay", type=float, default=0.05)
    parser.add_argument("--weight_decay", type=float, default=1e-2)

    parser.add_argument("--fp16", default=False, action="store_true")
    parser.add_argument("--bf16", default=False, action="store_true")
    parser.add_argument("--seed", type=int, default=0)

    # parser.add_argument("--output_dir", type=str, default="./checkpoints")
    parser.add_argument("--log_freq", default=1, type=int)
    parser.add_argument("--eval_freq", default=250, type=int)
    # parser.add_argument("--save_freq", default=250, type=int)
    return parser.parse_args()


def run_training(args, train_data, val_data, output_dir):
    model = AutoModelForCausalLM.from_pretrained(args.model_ckpt, use_auth_token=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model_ckpt, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.add_special_tokens({'pad_token': '[PAD]'})
        model.resize_token_embeddings(len(tokenizer))
    train_data.start_iteration = 0

    save_freq = math.trunc(int(len(train_data)) / int(args.batch_size))
    print('\n\n\n\n\nSaving Frequency: ', save_freq)

    print(f"Starting main loop")
    training_args = TrainingArguments(
        dataloader_drop_last=True,
        evaluation_strategy="steps",
        num_train_epochs=args.num_epochs,
        max_steps=args.max_steps,
        eval_steps=args.eval_freq,
        # save_steps=args.save_freq,
        save_steps=save_freq,
        logging_steps=args.log_freq,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        lr_scheduler_type=args.lr_scheduler_type,
        warmup_steps=args.num_warmup_steps,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        weight_decay=args.weight_decay,
        fp16=args.fp16,
        bf16=args.bf16,
        optim=args.optim,
        output_dir=output_dir,
        # run_name="apps-train",
        run_name=args.dataset+'-train',
        # report_to="wandb",
    )

    trainer = Trainer(model=model, tokenizer=tokenizer, args=training_args, train_dataset=train_data, eval_dataset=val_data,)


    ############################################
    args.num_gpus = torch.cuda.device_count()   # 1
    n_samples = len(train_data)
    n_samples_per_step = args.batch_size * args.num_gpus * args.gradient_accumulation_steps

    eval_steps = math.ceil((n_samples // n_samples_per_step) * args.ratio_samples_per_eval_step)
    trainer.add_callback(SaveBestModelCallback(trainer, eval_steps, output_dir))
    # eval_results = trainer.evaluate()
    # logger.info(f"Evaluation loss before training: {round(eval_results['eval_loss'], 4)}")
    if 'finetuning/' in args.model_ckpt:
        trainer.train(resume_from_checkpoint=args.model_ckpt)
    else:
        trainer.train()
    ############################################

    # print("Training...")
    # trainer.train()
    # print("saving last checkpoint of the model")
    # model.save_pretrained(os.path.join(output_dir, "final_checkpoint/"))

def main(args, output_dir):
    # dataset = load_dataset("codeparrot/apps", split="train")
    # dataset = load_dataset("neulab/conala", split="train")

    print(f"load_{args.dataset}_train_dataset")
    dataset_loading_func = globals().get(f"load_{args.dataset}_train_dataset")
    dataset, intent_column, code_column = dataset_loading_func()

    if args.dataset == 'apps':
        train_set = APPSBaseDataset(dataset=dataset, max_tokens=args.max_length, tokenizer_path=args.model_ckpt)
    elif args.dataset == 'conala':
        train_set = CoNaLaBaseDataset(dataset=dataset, max_tokens=args.max_length, tokenizer_path=args.model_ckpt)
        CoNaLaBaseDataset(dataset, max_tokens=1024, tokenizer_path=model)
    else:
        train_set = BaseDataset(dataset=dataset, max_tokens=args.max_length, tokenizer_path=args.model_ckpt,
                                intent_column=intent_column, code_column=code_column,
                                test_inclusion=args.test_inclusion)
    # elif args.dataset == 'conala':
    #     train_set = CoNaLaBaseDataset(dataset=dataset, max_tokens=args.max_length, tokenizer_path=args.model_ckpt)
    # elif args.dataset == 'codealpaca':
    #     train_set = CodeAlpacaBaseDataset(dataset=dataset, max_tokens=args.max_length, tokenizer_path=args.model_ckpt)
    #
    # dataset_loading_func = globals().get(f"load_{args.dataset}_train_dataset")
    # train_set = dataset_loading_func()

    # train_set = BaseDataset(dataset=dataset, max_tokens=args.max_length, tokenizer_path=args.model_ckpt, intent_column=intent_column, code_column=code_column, test_inclusion=args.test_inclusion)

    dataset.shuffle(seed=args.seed)
    train_size = int(0.95 * len(train_set))
    train_data, val_data = torch.utils.data.random_split(train_set, [train_size, len(train_set) - train_size], generator=torch.Generator().manual_seed(args.seed),)
    print(f"size of training data {len(train_data)}\nsize of validation data {len(val_data)}")
    run_training(args, train_data, val_data, output_dir)    ###

    # dataset_loading_func = globals().get(f"load_{args.dataset}_train_dataset")
    # datasets, intent_column, code_column = dataset_loading_func()
    # run_training(args, datasets['train'], datasets['validation'], output_dir)  ###

if __name__ == "__main__":
    args = get_args()
    set_seed(args.seed)
    base_path = 'checkpoints/'
    checkpoint_output_dir = base_path + '%s_%s_%s_%s_%s_%s_%s_%s' % (args.model_ckpt.split('/')[-1], args.dataset, args.num_epochs, args.batch_size, args.gradient_accumulation_steps, args.learning_rate, args.weight_decay, args.optim)
    os.makedirs(checkpoint_output_dir, exist_ok=True)
    logging.set_verbosity_error()
    main(args, checkpoint_output_dir)
