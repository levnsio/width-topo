import time
import os
import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
from unet import UNet
import numpy as np
import random
import logging
from src import toponlstd

try:
    import matplotlib.pyplot as plt

    figure = plt.figure()
    matplotlib = True
    plt.close(figure)
except:
    matplotlib = False
    pass

random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
torch.cuda.manual_seed_all(42)


def time_synchronized():
    torch.cuda.synchronize() if torch.cuda.is_available() else None
    return time.time()


def main():

    classes = 1
    k = 'data'
    if not os.path.exists("./" + k):
        os.mkdir("./" + k)
    weights_path = "./save_weights/" + k + '.pth'
    root = './dataset'
    os.environ['CUDA_VISIBLE_DEVICES'] = "0"
    data_root = os.path.join(root, "data")

    mean = 0.1401
    std = 0.1351

    # get devices
    device = torch.device("cuda:{}".format(0) if torch.cuda.is_available() else "cpu")
    print("using {} device.".format(device))

    for i in os.listdir(os.path.join(data_root, 'img')):
        if i.endswith('6.png'):
            img_name = i.split('.')[0]
            print(img_name)

            img_path = os.path.join(data_root, "img", i)

            original_img = Image.open(img_path).convert('RGB')

            data_transform = transforms.Compose([transforms.CenterCrop((280, 280)),
                                                 transforms.ToTensor(),
                                                 transforms.Normalize(mean=mean, std=std)])
            img = data_transform(original_img)
            # expand batch dimension
            img = torch.unsqueeze(img, dim=0)

            # create UNet model
            model = UNet(in_channels=3, num_classes=classes + 1, base_c=64)
            # load weights
            model.load_state_dict(torch.load(weights_path, map_location='cpu')['model'])
            model.to(device)

            model.eval()  # 进入验证模式
            with torch.no_grad():
                img_height, img_width = img.shape[-2:]
                init_img = torch.zeros((1, 3, img_height, img_width), device=device)
                model(init_img)
                t_start = time_synchronized()
                output = model(img.to(device))
                t_end = time_synchronized()
                print("inference time: {}".format(t_end - t_start))

            prediction = output.argmax(1).squeeze(0)
            prediction = prediction.to("cpu").numpy().astype(np.uint8)
            prediction[prediction == 1] = 255
            mask = Image.fromarray(prediction)
            mask.save(os.path.join('./' + k, img_name + '.png'))

            unary = output.clone()

            # toponlstd parameter
            conf = {
                'img_name': img_name,
                'topo_iter': 101,
                'topo_dim': 1,
                'num_iter': 30,
                'neighborhood_size': 7,
                'blur': 0,
                'merge': True,
                'norm': 'none',
                'reg_lambda': 'vector',
                # "unary_weight": 1,
                "reg_lambda_init": 0.02,
                # "learnable_eps": False,

                'trainable': True,
                # 'learnable_delta': False,
                'logsoftmax': True,  # use logsoftmax for numerical stability
                # 'softmax': True,
                'final_softmax': False,

                'pos_feats': {
                    'sdims': 3,
                    'compat': 2,
                },
                'col_feats': {
                    'sdims': 3,
                    'schan': 1,  # schan depend on the input scale.
                    # use schan = 13 for images in [0, 255]
                    # for normalized images in [-0.5, 0.5] try schan = 0.1
                    'compat': 10,
                    'use_bias': False
                },
                "trainable_bias": False,
                "pyinn": False
            }
            shape = unary.shape[2:4]
            num_classes = unary.shape[1]

            transf = transforms.Compose([transforms.CenterCrop((280, 280)),
                                         transforms.ToTensor()])
            img_nlstd = transf(original_img).unsqueeze(0) * 255.0

            toponlstd_model = toponlstd.nlstd_topo_layer(conf=conf, shape=shape, nclasses=num_classes).to(device)
            toponlstd_model.train()

            logging.info("Start Computation.")
            # For gpu
            output_post = toponlstd_model(unary, img_nlstd.to(device))
            prediction_post = output_post.argmax(1).squeeze(0)
            prediction_post = prediction_post.to("cpu").numpy().astype(np.uint8)
            # 将前景对应的像素值改成255(白色)
            prediction_post[prediction_post == 1] = 255
            mask_post = Image.fromarray(prediction_post)

            mask_post.save(os.path.join('./' + k, img_name + '.png'))


if __name__ == '__main__':
    main()

