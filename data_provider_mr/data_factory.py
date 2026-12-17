import numpy as np
import pandas as pd
import pywt
import torch
from torch.utils.data import Dataset, DataLoader

class Dataset_MODWT(Dataset):
    def __init__(self, root_path, data_path, flag, size, features, target, timeenc, freq, wavelet='coif1', level=3):
        self.seq_len = size[0]
        self.label_len = size[1]
        self.pred_len = size[2]
        self.wavelet = wavelet
        self.level = level

        # Load dataset
        full_path = root_path + data_path
        df = pd.read_csv(full_path)
        self.data = self.apply_modwt(df)

        # Normalize MODWT data
        self.mean = self.data.mean(axis=0)
        self.std = self.data.std(axis=0)
        self.data = (self.data - self.mean) / (self.std + 1e-6)

        # Create train/val/test splits
        num_samples = len(self.data)
        border1s = {'train': 0, 'val': int(num_samples * 0.7), 'test': int(num_samples * 0.9)}
        border2s = {'train': int(num_samples * 0.7), 'val': int(num_samples * 0.9), 'test': num_samples}

        self.border1 = border1s[flag]
        self.border2 = border2s[flag]

    def apply_modwt(self, df):
        # Process datetime to create time encoding features
        df['date'] = pd.to_datetime(df['date'])
        df['hour'] = df['date'].dt.hour / 23.0
        df['minute'] = df['date'].dt.minute / 59.0
        df['dayofweek'] = df['date'].dt.dayofweek / 6.0
        df['month'] = df['date'].dt.month / 12.0

        # Store time mark features
        self.mark_data = df[['hour', 'minute', 'dayofweek', 'month']].values

        # Apply MODWT to numeric weather features (excluding time encodings)
        numeric_df = df.select_dtypes(include=[np.number]).drop(columns=['hour', 'minute', 'dayofweek', 'month'])
        transformed_channels = []
        min_len = len(numeric_df)

        for col in numeric_df.columns:
            series = df[col].values
            coeffs = pywt.wavedec(series, wavelet=self.wavelet, level=self.level, mode='periodization')
            coeffs_flat = np.concatenate(coeffs, axis=0)[:min_len]
            transformed_channels.append(coeffs_flat)

        return np.stack(transformed_channels, axis=1)

    def __getitem__(self, index):
        s_begin = self.border1 + index
        s_end = s_begin + self.seq_len
        r_begin = s_end - self.label_len
        r_end = r_begin + self.label_len + self.pred_len

        seq_x = self.data[s_begin:s_end]
        seq_y = self.data[r_begin:r_end]
        x_mark = self.mark_data[s_begin:s_end]
        y_mark = self.mark_data[r_begin:r_end]

        return (
            torch.tensor(seq_x, dtype=torch.float32),
            torch.tensor(seq_y, dtype=torch.float32),
            torch.tensor(x_mark, dtype=torch.float32),
            torch.tensor(y_mark, dtype=torch.float32)
        )

    def __len__(self):
        return self.border2 - self.border1 - self.seq_len - self.pred_len + 1


# Register dataset under multiple aliases
data_dict = {
    'MODWT': Dataset_MODWT,
    'weather': Dataset_MODWT,
    'custom': Dataset_MODWT,
}

def data_provider(args, flag):
    Data = data_dict[args.data]
    timeenc = 0 if args.embed != 'timeF' else 1

    if flag == 'test':
        shuffle_flag = False
        drop_last = False
        batch_size = args.batch_size
        freq = args.freq
    elif flag == 'pred':
        shuffle_flag = False
        drop_last = False
        batch_size = 1
        freq = args.freq
    else:
        shuffle_flag = True
        drop_last = True
        batch_size = args.batch_size
        freq = args.freq

    data_set = Data(
        root_path=args.root_path,
        data_path=args.data_path,
        flag=flag,
        size=[args.seq_len, args.label_len, args.pred_len],
        features=args.features,
        target=args.target,
        timeenc=timeenc,
        freq=freq
        # wavelet can be overridden via args if needed
    )
    print(flag, len(data_set))
    data_loader = DataLoader(
        data_set,
        batch_size=batch_size,
        shuffle=shuffle_flag,
        num_workers=args.num_workers,
        drop_last=drop_last)
    return data_set, data_loader
