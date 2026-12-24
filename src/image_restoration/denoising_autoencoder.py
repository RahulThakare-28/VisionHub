
import torch
import torch.nn as nn



class DenoisingAutoencoderUNet(nn.Module):

    def __init__(self):
        super().__init__()

        """
            it accept the input shape (B,C,H,W)-> 3x256x256
        """

        # define architecture DAE U-Net architecture
        #------------------------------
        #-------Encoder------------------
        self.encoderBlock1 = nn.Sequential(
            nn.Conv2d(in_channels=3, out_channels=64, kernel_size=(3,3), stride=1, padding=1), # same -> 1
            nn.ReLU(),
            nn.Conv2d(in_channels=64, out_channels=64, kernel_size=(3,3), stride=1, padding=1),
            nn.ReLU()
        )
        self.maxPool1 = nn.MaxPool2d(kernel_size=(2,2), stride=2)

        self.encoderBlock2 = nn.Sequential(
            nn.Conv2d(in_channels=64, out_channels=128, kernel_size=(3,3), stride=1, padding=1),
            nn.ReLU(),
            nn.Conv2d(in_channels=128, out_channels=128, kernel_size=(3,3), stride=1, padding=1),
            nn.ReLU()
        )
        self.maxPool2 = nn.MaxPool2d(kernel_size=(2,2), stride=2)

        self.encoderBlock3 = nn.Sequential(
            nn.Conv2d(in_channels=128, out_channels=256, kernel_size=(3,3), stride=1, padding=1),
            nn.ReLU(),
            nn.Conv2d(in_channels=256, out_channels=256, kernel_size=(3,3), stride=1, padding=1),
            nn.ReLU()
        )
        self.maxPool3 = nn.MaxPool2d(kernel_size=(2,2), stride=2)

        self.encoderBlock4 = nn.Sequential(
            nn.Conv2d(in_channels=256, out_channels=512, kernel_size=(3,3), stride=1, padding=1),
            nn.ReLU(),
            nn.Conv2d(in_channels=512, out_channels=512, kernel_size=(3,3), stride=1, padding=1),
            nn.ReLU()
        )
        self.maxPool4 = nn.MaxPool2d(kernel_size=(2,2), stride=2)
        #--------------Encoder Complete ------------------------------------------

        #--------------Bottleneck/ latent space-----------------------------------
        self.bottleneck = nn.Sequential(
            nn.Conv2d(in_channels=512, out_channels=1024, kernel_size=(3,3), stride=1, padding=1),
            nn.ReLU(),
            nn.Conv2d(in_channels=1024, out_channels=1024, kernel_size=(3,3), stride=1, padding=1),
            nn.ReLU()
        )
        #--------------Bottleneck complete ---------------------------------------

        #--------------Decoder----------------------------------------------------
        self.upsampling4 = nn.ConvTranspose2d(in_channels=1024, out_channels=512, kernel_size=(2,2), stride=2, padding=0)

        self.decoderBlock4 = nn.Sequential(
            nn.Conv2d(in_channels=1024, out_channels=512, kernel_size=(3,3), stride=1, padding=1),
            nn.ReLU(),
            nn.Conv2d(in_channels=512, out_channels=512, kernel_size=(3,3), stride=1, padding=1),
            nn.ReLU()
        )

        self.upsampling3 = nn.ConvTranspose2d(in_channels=512, out_channels=256, kernel_size=(2,2), stride=2, padding=0)

        self.decoderBlock3 = nn.Sequential(
            nn.Conv2d(in_channels=512, out_channels=256, kernel_size=(3,3), stride=1, padding=1),
            nn.ReLU(),
            nn.Conv2d(in_channels=256, out_channels=256, kernel_size=(3,3), stride=1, padding=1),
            nn.ReLU()
        )

        self.upsampling2 = nn.ConvTranspose2d(in_channels=256, out_channels=128, kernel_size=(2,2), stride=2, padding=0)

        self.decoderBlock2 = nn.Sequential(
            nn.Conv2d(in_channels=256, out_channels=128, kernel_size=(3,3), stride=1, padding=1),
            nn.ReLU(),
            nn.Conv2d(in_channels=128, out_channels=128, kernel_size=(3,3), stride=1, padding=1),
            nn.ReLU()
        )

        self.upsampling1 = nn.ConvTranspose2d(in_channels=128, out_channels=64, kernel_size=(2,2), stride=2, padding=0)

        self.decoderBlock1 = nn.Sequential(
            nn.Conv2d(in_channels=128, out_channels=64, kernel_size=(3,3), stride=1, padding=1),
            nn.ReLU(),
            nn.Conv2d(in_channels=64, out_channels=64, kernel_size=(3,3), stride=1, padding=1),
            nn.ReLU()
        )
        #-------------Decoder complete------------------------------------------
        self.finalConv = nn.Conv2d(in_channels=64, out_channels=3, kernel_size=(1,1))
        #  remain : activation function decision


    def forward(self, x):

        encoder1 = self.encoderBlock1(x)
        maxpool1 = self.maxPool1(encoder1)

        encoder2 = self.encoderBlock2(maxpool1)
        maxpool2 = self.maxPool2(encoder2)

        encoder3 = self.encoderBlock3(maxpool2)
        maxpool3 = self.maxPool3(encoder3)

        encoder4 = self.encoderBlock4(maxpool3)
        maxpool4 = self.maxPool4(encoder4) 

        latent_space = self.bottleneck(maxpool4)

        upsam4 = self.upsampling4(latent_space)
        upsamplingConcatSkip4 = torch.cat([upsam4, encoder4], dim=1) #dim=1 for channels
        decoder4 = self.decoderBlock4(upsamplingConcatSkip4)

        upsam3 = self.upsampling3(decoder4)
        upsamplingConcatSkip3 = torch.cat([upsam3, encoder3], dim=1)
        decoder3 = self.decoderBlock3(upsamplingConcatSkip3)

        upsam2 = self.upsampling2(decoder3)
        upsamplingConcatSkip2 = torch.cat([upsam2, encoder2], dim=1)
        decoder2 = self.decoderBlock2(upsamplingConcatSkip2)

        upsam1 = self.upsampling1(decoder2)
        upsamplingConcatSkip1 = torch.cat([upsam1, encoder1], dim=1)
        decoder1 = self.decoderBlock1(upsamplingConcatSkip1)

        output = self.finalConv(decoder1)

        return output





if __name__ == "__main__":
    
    model = DenoisingAutoencoderUNet()
    x = torch.randn(1, 3, 256, 256)
    output = model(x)        
    print(output.shape)
