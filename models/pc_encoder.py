import torch
import torch.nn as nn
from timm.models.layers import DropPath
import torch.nn.functional as F
import math

class MLP(nn.Module):
    def __init__(
        self,
        in_features,
        hidden_features=None,
        out_features=None,
        act_layer=nn.GELU,
        drop=0.0,
    ):
        super().__init__()

        out_features = out_features or in_features
        hidden_features = hidden_features

        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)
        
        self.tfts_gamma_1, self.tfts_beta_1 = init_tfts(hidden_features)
        self.tfts_gamma_2, self.tfts_beta_2 = init_tfts(out_features)

    def forward(self, x):

        x = self.fc1(x)
        x= apply_tfts(x, self.tfts_gamma_1, self.tfts_beta_1)
        x = self.act(x)
        x = self.drop(x)

        x = self.fc2(x)
        x = apply_tfts(x, self.tfts_gamma_2, self.tfts_beta_2)
        x = self.drop(x)

        return x


class Attention(nn.Module):
    def __init__(
        self,
        dim,
        num_heads=8,
        qkv_bias=False,
        qkv_scale=None,
        attn_drop=0.0,
        proj_drop=0.0,
    ):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qkv_scale or head_dim**-0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)


        self.tfts_gamma_1, self.tfts_beta_1 = init_tfts(dim * 3)
        self.tfts_gamma_2, self.tfts_beta_2 = init_tfts(dim)
    def forward(self, x):
        B, N, C = x.shape
        qkv = apply_tfts(self.qkv(x), self.tfts_gamma_1,
                    self.tfts_beta_1).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        x = (
            (attn @ v).transpose(1, 2).reshape(B, N, C)
        )  # attn@v: (B H N D) -> ( H N H D) 
        x = self.proj(x)
        x = apply_tfts(x, self.tfts_gamma_2, self.tfts_beta_2)
        x = self.proj_drop(x)
        return x


class Block(nn.Module):
    def __init__(
        self,
        dim,
        num_heads,
        mlp_ratio=4.0,
        qkv_bias=False,
        qk_scale=None,
        drop=0.0,
        attn_drop=0.0,
        drop_path=0.0,
        act_layer=nn.GELU,
        norm_layer=nn.LayerNorm,
        rank=64,
        adapter_drop=0.2
    ):
        super().__init__()

        self.norm1 = norm_layer(dim)

        self.norm2 = norm_layer(dim)

        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = MLP(
            in_features=dim,
            hidden_features=mlp_hidden_dim,
            act_layer=act_layer,
            drop=drop,
        )

        self.attn = Attention(
            dim,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            qkv_scale=qk_scale,
            attn_drop=attn_drop,
            proj_drop=drop,
        )
        self.drop_path1 = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.drop_path2 = DropPath(drop_path) if drop_path > 0. else nn.Identity()

        self.adapter = Adapter(d_model=dim, bottleneck=rank, dropout=adapter_drop)
        self.tfts_gamma_1, self.tfts_beta_1 = init_tfts(dim)
        self.tfts_gamma_2, self.tfts_beta_2 = init_tfts(dim)

    def forward(self, x,text_feat):
        x = x + self.drop_path1(self.attn(apply_tfts(self.norm1(x),self.tfts_gamma_1, self.tfts_beta_1)))
        h=x
        x=self.norm2(x)
        x = apply_tfts(x, self.tfts_gamma_2, self.tfts_beta_2)
        adapter_mlp=self.adapter(x,text_feat)
        x = self.mlp(x) + adapter_mlp
        x = h + self.drop_path2(x)
        return x


class TransformerPCEncoder(nn.Module):
    def __init__(
        self,
        embed_dim=384,
        depth=12,
        num_heads=6,
        mlp_ratio=4,
        qkv_bias=False,
        qk_scale=None,
        drop_rate=0.0,
        attn_drop_rate=0.0,
        drop_path_rate=0.0,
    ):
        super().__init__()

        self.blocks = nn.ModuleList(
            [
                Block(
                    dim=embed_dim,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    qkv_bias=qkv_bias,
                    qk_scale=qk_scale,
                    drop=drop_rate,
                    attn_drop=attn_drop_rate,
                    drop_path=(
                        drop_path_rate[i]
                        if isinstance(drop_path_rate, list)
                        else drop_path_rate
                    ),
                )
                for i in range(depth)
            ]
        )

    def forward(self, x,text_feat):
        for _, block in enumerate(self.blocks):
            x = block(x,text_feat)
        return x


def apply_tfts(x, gamma, beta):
    assert gamma.shape == beta.shape
    if x.shape[-1] == gamma.shape[0]:
        return x * gamma + beta
    elif x.shape[1] == gamma.shape[0]:
        return x * gamma.view(1, -1, 1, 1) + beta.view(1, -1, 1, 1)
    else:
        raise ValueError('the input tensor shape does not match the shape of the scale factor.')
    
def init_tfts(dim):
    gamma = nn.Parameter(torch.ones(dim))
    beta = nn.Parameter(torch.zeros(dim))
    nn.init.normal_(gamma, mean=1, std=.02)
    nn.init.normal_(beta, std=.02)
    return gamma, beta

class Adapter(nn.Module):
    def __init__(self,
                 d_model=None,
                 out_dim=None,
                 bottleneck=None,
                 dropout=0.0,
                 adapter_layernorm_option="in",
                 use_square=False):
        super().__init__()
        self.n_embd = d_model
        self.down_size = bottleneck
        self.use_square = use_square
        self.adapter_layernorm_option = adapter_layernorm_option

        self.adapter_layer_norm_before = nn.LayerNorm(self.n_embd) if (adapter_layernorm_option in ["in", "out"]) else None

        self.point_scale = nn.Linear(self.n_embd, 1) 
        self.text_scale = nn.Linear(self.n_embd, 1)   
        self.scale_fusion = nn.Linear(2, 1)           

        self.down_proj = nn.Linear(self.n_embd, self.down_size)
        self.non_linear_func = nn.GELU()
        out_dim = out_dim or self.n_embd
        self.up_proj = nn.Linear(self.down_size, out_dim)
        self.dropout = dropout

        self.text_norm = nn.LayerNorm(self.n_embd)

        with torch.no_grad():
            nn.init.kaiming_uniform_(self.down_proj.weight, a=math.sqrt(5))
            nn.init.zeros_(self.up_proj.weight)
            nn.init.zeros_(self.down_proj.bias)
            nn.init.zeros_(self.up_proj.bias)
            
            nn.init.kaiming_uniform_(self.point_scale.weight, a=math.sqrt(5))
            nn.init.kaiming_uniform_(self.text_scale.weight, a=math.sqrt(5))
            nn.init.zeros_(self.point_scale.bias)
            nn.init.zeros_(self.text_scale.bias)
            nn.init.constant_(self.scale_fusion.weight, 0.5)  
            nn.init.zeros_(self.scale_fusion.bias)

            if self.adapter_layer_norm_before is not None:
                nn.init.constant_(self.adapter_layer_norm_before.weight, 1.0)
                nn.init.constant_(self.adapter_layer_norm_before.bias, 0.0)

    def forward(self, x, text_feat, add_residual=False, residual=None):
        """
        输入：
            x: 点云特征，形状 [B, N, d]（B=批次，N=token数，d=特征维度）
            text_feat: 文本特征（如BERT输出），形状 [B, d]
            add_residual: 是否添加残差连接
            residual: 残差特征（默认用x）
        输出：
            adapter_out: 文本引导的Adapter输出，形状 [B, N, d]
            internal_prompt: 跨模态内部Prompt，形状 [B, 1, d]（贴合文献）
        """
        residual = x if residual is None else residual
        B, N, d = x.shape

        if self.adapter_layernorm_option == 'in':
            x = self.adapter_layer_norm_before(x)

        point_scale_score = self.point_scale(x)  
        text_scale_score = self.text_scale(text_feat)  

        text_scale_score_global = torch.max(text_scale_score, dim=1, keepdim=True)[0].expand_as(point_scale_score)

        scale_cat = torch.cat([point_scale_score, text_scale_score_global], dim=-1)  
        dynamic_scale = F.relu(self.scale_fusion(scale_cat)) 

        down = self.down_proj(x)  # [B, N, bottleneck]
        down = self.non_linear_func(down)
        down = F.dropout(down, p=self.dropout, training=self.training)
        up = self.up_proj(down)   # [B, N, d]

        adapter_out = up * dynamic_scale  # [B, N, d]

        if self.adapter_layernorm_option == 'out':
            adapter_out = self.adapter_layer_norm_before(adapter_out)

        if add_residual:
            adapter_out = adapter_out + residual

        return adapter_out
    