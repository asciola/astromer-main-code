import torch
import tensorflow as tf

# Configure GPU memory growth (first)
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        print(f"[INFO] Enabled memory growth for {len(gpus)} GPU(s)")
    except RuntimeError as e:
        print(f"[WARNING] Could not set memory growth: {e}")

from tensorflow.keras import mixed_precision
mixed_precision.set_global_policy('mixed_bfloat16')

import argparse
import math
import toml
import os

from tensorflow.keras.optimizers import Adam
from datetime import datetime

from src.training.scheduler import CustomSchedule, WarmupCosineDecay
from src.training.utils import train

from presentation.pipelines.steps.model_design import build_model, load_pt_model
from presentation.pipelines.steps.load_data import build_loader
from presentation.pipelines.steps.metrics import evaluate_ft

import subprocess
import sys

def verify_gpu_setup():
    """Print what TensorFlow and the hardware see. Returns (TF GPUs, nvidia-smi name)."""
    print("-" * 30)
    print("DEVICE HARDWARE CHECK")
    
    # Check TensorFlow's perspective
    gpus = tf.config.list_physical_devices('GPU')
    if not gpus:
        print("CRITICAL: No GPUs found by TensorFlow!")
    else:
        for gpu in gpus:
            print(f"TensorFlow found: {gpu}")

    # Check the actual hardware name via nvidia-smi
    gpu_name = None
    try:
        gpu_name = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            encoding="utf-8"
        ).strip()
        print(f"Hardware Identity: {gpu_name}")
        
        if not gpus:
            print("CRITICAL: the hardware has a GPU, but TensorFlow cannot use it.")
        elif "H200" in gpu_name:
            print("SUCCESS: Running on NVIDIA H200 (Hopper).")
        else:
            print(f"WARNING: Expected H200 but found {gpu_name}. Metrics may vary.")
            
    except Exception as e:
        print(f"Could not run nvidia-smi: {e}")
    print("-" * 30 + "\n")
    return gpus, gpu_name

TF_GPUS, HW_GPU = verify_gpu_setup()


def require_gpu(opt):
    """Stop, rather than train on the CPU, when --gpu asks for a GPU TensorFlow cannot see.

    Training silently fell back to the CPU this way on an allocated H200 (about 6.6 s
    per batch). --gpu -1 trains on the CPU on purpose."""
    if opt.gpu in ('-1', '') or TF_GPUS:
        return
    seen = (f"The hardware has a GPU ({HW_GPU}), so TensorFlow cannot load CUDA: "
            "a library, driver or environment problem." if HW_GPU else
            "No GPU is visible at all (nvidia-smi did not run): is this a GPU node, "
            "and did the job request one (--gres=gpu:1)?")
    sys.exit(f"[ERROR] --gpu {opt.gpu} asks for a GPU, but TensorFlow found none. {seen}\n"
             "  TensorFlow's own reason is in its startup log:\n"
             "    TF_CPP_MIN_LOG_LEVEL=0 python -c \"import tensorflow as tf; "
             "print(tf.config.list_physical_devices('GPU'))\"\n"
             "  Pass --gpu -1 to train on the CPU on purpose.")

def replace_config(source, target):
    for key in ['data', 'no_cache', 'exp_name', 'checkpoint', 
                'gpu', 'lr', 'bs', 'patience', 'num_epochs', 'scheduler']:
        target[key] = source[key]
    return target

def run(opt):
    require_gpu(opt)
    os.environ["CUDA_VISIBLE_DEVICES"] = opt.gpu

    ROOT = './presentation/'
    trial = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    EXPDIR = os.path.join(ROOT, 'results', opt.exp_name, trial, 'pretraining')
    print('[INFO] Saving weights on {}'.format(EXPDIR))
    os.makedirs(EXPDIR, exist_ok=True)
    # ======= MODEL ========================================
    if opt.checkpoint != '-1':
        print('[INFO] Restoring previous training')
        astromer, pconfig = load_pt_model(opt.checkpoint, optimizer=None)
        opt.__dict__ = replace_config(source=opt.__dict__, target=pconfig)
    else:
        astromer = build_model(opt.__dict__)
        
    # ========== DATA ========================================
    loaders = build_loader(data_path=opt.data, 
                           params=opt.__dict__,
                           batch_size=opt.bs,
                           debug=opt.debug,
                           normalize=opt.norm,
                           sampling=opt.sampling,
                           repeat=opt.repeat,
                           return_test=False,   # pretraining never uses a test split
                           )

    # ========== COMPILE =====================================
    if opt.scheduler:
        print('[INFO] Using Custom Scheduler')
        lr = CustomSchedule(d_model=int(opt.head_dim*opt.num_heads))
    elif opt.cosine_scheduler:
        print('[INFO] Using Cosine Scheduler')
        steps_per_epoch = sum(1 for _ in loaders['train'])
        print(f'[INFO] Steps per epoch: {steps_per_epoch}')
        warmup_steps = steps_per_epoch * opt.warmup_epochs  # warmup_steps is really warmup epochs
        total_steps = steps_per_epoch * opt.num_epochs
        lr = WarmupCosineDecay(base_lr=opt.lr,
                               warmup_steps=warmup_steps,
                               total_steps=total_steps)
    else:
        lr = opt.lr

    optimizer = Adam(lr, 
                     beta_1=0.9,
                     beta_2=0.98,
                     epsilon=1e-9,
                     clipnorm=1.0,
                     name='astromer_optimizer_with_clipnorm')

    with open(os.path.join(EXPDIR, 'config.toml'), 'w') as f:
        toml.dump(opt.__dict__, f)

    
    train(astromer, optimizer, 
          train_data=loaders['train'], 
          validation_data=loaders['validation'], 
          num_epochs=2 if opt.debug else opt.num_epochs, 
          es_patience=opt.patience, 
          project_folder=EXPDIR,
          resume_from=opt.checkpoint if opt.checkpoint != '-1' else None)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()

    # ==== ECOSYSTEM ==================================================
    parser.add_argument('--exp-name', default='alcock_test', type=str,
                    help='Project name')    
    parser.add_argument('--checkpoint', default='-1', type=str,
                        help='Restore training by using checkpoints. This is the route to the checkpoint folder.')
    parser.add_argument('--gpu', default='-1', type=str,
                        help='GPU to be used. -1 means no GPU will be used')
    parser.add_argument('--debug', action='store_true', help='a debugging flag to be used when testing.')


    # ==== DATA =======================================================
    parser.add_argument('--data', default='./data/records/alcock/fold_0/alcock', type=str,
                    help='Data folder where tf.record files are located')
    parser.add_argument('--repeat', default=1, type=int,
                        help='repeat data')
    parser.add_argument('--window-size', default=200, type=int,
                        help='windows size of the PSFs')
    parser.add_argument('--no-cache', action='store_true', help='no cache dataset')
    parser.add_argument('--probed', default=0.5, type=float,
                        help='Probed percentage')
    parser.add_argument('--rs', default=0.2, type=float,
                        help='Probed fraction to be randomized or unmasked')
    parser.add_argument('--same', default=0.2, type=float,
                        help='Fraction to make visible during masked-self attention while evaluating during loss')
    parser.add_argument('--norm', default='zero-mean', type=str,
                        help='normalization: zero-mean - random-mean')
    parser.add_argument('--sampling', action='store_true', help='sampling windows')
    parser.add_argument('--no-msk-token', action='store_true',
                        help='Replace masked steps with a fixed 0 instead of a learned [MSK] token')
    parser.add_argument('--legacy-mask', dest='apply_msk_token', action='store_false',
                        help='Reproduce models trained before the [MSK] token fix: masked steps '
                             'keep their true values in the input, so the encoder can read '
                             'them. Only for comparisons with those models.')

    # ==== TRAINING ===================================================
    parser.add_argument('--lr', default=1e-5, type=float,
                        help='learning rate')
    parser.add_argument('--bs', default=16, type=int,
                        help='Batch size')
    parser.add_argument('--patience', default=20, type=int,
                        help='Earlystopping threshold in number of epochs')
    parser.add_argument('--num_epochs', default=10000, type=int,
                        help='Number of epochs')
    parser.add_argument('--scheduler', action='store_true', help='Use Custom Scheduler during training')
    parser.add_argument('--cosine-scheduler', action='store_true', help='Use Cosine Scheduler during training')
    parser.add_argument('--warmup-epochs', default=3, type=int,
                        help='Number of warmup epochs')
    parser.add_argument('--correct-loss', action='store_true', help='Use error bars to weigh loss')

    # ==== MODEL ======================================================
    parser.add_argument('--arch', default='base', type=str,
                        help='Astromer architecture: "zero" (paper) or "base"(new version)')
    parser.add_argument('--num-layers', default=2, type=int,
                        help='Number of Attention Layers')
    parser.add_argument('--num-heads', default=4, type=int,
                        help='Number of heads within the attention layer')
    parser.add_argument('--head-dim', default=64, type=int,
                        help='Head dimension')
    parser.add_argument('--pe-dim', default=256, type=int,
                        help='Positional encoder size - i.e., Number of frequencies')
    parser.add_argument('--pe-base', default=10000, type=int,
                        help='Positional encoder base')
    parser.add_argument('--pe-exp', default=2, type=int,
                        help='Positional encoder exponent')
    parser.add_argument('--mixer', default=128, type=int,
                        help='Units to be used on the hidden layer of a feed-forward network that combines head outputs within an attention layer')
    parser.add_argument('--dropout', default=0., type=float,
                        help='Dropout to use on the output of each attention layer (before mixer layer)')
    parser.add_argument('--m-alpha', default=-1000000000, type=float,
                        help='Alpha used within mask self-attention. -1e9 by default. Use 1 for "zero" arch')
    parser.add_argument('--mask-format', default='K', type=str,
                        help='mask on Query and Key tokens (QK) or Query tokens only (Q)')
    parser.add_argument('--loss-format', default='rmse', type=str,
                        help='what consider during loss: rmse - mse - p')
    parser.add_argument('--use-leak', action='store_true',
                        help='Use Custom Scheduler during training')  
    parser.add_argument('--temperature', default=0., type=float,
                        help='Temperature used within the softmax argument')
    parser.add_argument('--use-kv-cache', action='store_true',
                        help='Use KV caching for performance')
    parser.add_argument('--latent-dim', type=int,
                        help="Number of latent dimensions for Multi-head Latent Attention (requires --use-kv-cache). Recommend 1/4 - 1/8 of num-heads * head-dim")
    parser.add_argument('--linear-attention', action='store_true',
                        help='Use linear attention (elu+1 kernel, O(L) in window size) instead of softmax. Requires --mask-format K and --temperature 0; incompatible with --use-kv-cache')





    opt = parser.parse_args()        
    run(opt)
