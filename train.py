import sys
from pathlib import Path


sys.path.append(str(Path(__file__).parent.parent))

from models.utils import get_model_cls, register, show_supported_models
from schemas import Args
from trainer import Trainer
from models.cogvideox1dot5_i2v.controlnetxs_trainer import CogVideoX1dot5I2VControlnetXsTrainer


import torch

torch.backends.cuda.matmul.allow_tf32 = True

def main():
    print('train started')
    args = Args.parse_args()
    print('train finished parsing args')
    # register(args.model_name, args.training_type, Trainer)
    show_supported_models()
    trainer_cls = get_model_cls(args.model_name, args.training_type)
    print('train finished getting model cls')
    trainer = trainer_cls(args)

    print('train finished getting trainer')
    trainer.fit()


if __name__ == "__main__":
    main()
