# 🌸 Flower Classifier Project

A fun AI project that can identify 102 different types of flowers from photos! Built with PyTorch and transfer learning as part of Udacity's AI Programming with Python Nanodegree.

## What it does
Point this AI at any flower photo and it'll tell you what type it is - from roses to orchids to daffodils. Pretty neat for when you're out in the garden wondering "what's that pretty flower?" 

## How it works
- Uses a pre-trained VGG16 neural network (because why reinvent the wheel?)
- Trained on thousands of flower images to get 75.5% accuracy
- Can run from command line or Jupyter notebook
- Takes about 10 seconds to classify a photo

## Dataset
This project uses the [102 Category Flower Dataset](https://www.robots.ox.ac.uk/~vgg/data/flowers/102/index.html) from the University of Oxford. The dataset contains 102 flower categories commonly found in the UK, with each class having between 40-258 images. Perfect for training our AI to recognize everything from daffodils to water lilies!

## Quick start
```bash
# Train your own model
python train.py flowers

# Predict a flower
python predict.py path/to/flower.jpg checkpoint.pth --category_names cat_to_name.json --top_k 5
```


