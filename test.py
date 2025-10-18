# Press the green button in the gutter to run the script.
from train_model import train_ds


if __name__ == '__main__':
    for batch in train_ds:
        print(len(batch))


if __name__ == '__main__':
    for batch in train_ds:
        print(len(batch))


if __name__ == '__main__':
    import matplotlib.pyplot as plt

    plt.figure(figsize=(10, 10))
    for images, labels in train_ds.take(1):
        for i in range(25):
            ax = plt.subplot(5, 5, i + 1)
            plt.imshow(images[i].numpy().astype("uint8"))
            #plt.title(class_names[labels[i]])
            plt.axis("off")