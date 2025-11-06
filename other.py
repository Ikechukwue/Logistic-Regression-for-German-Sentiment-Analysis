import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Arrow

def draw_box(ax, xy, text, width=2, height=1, color='lightblue'):
    box = FancyBboxPatch(xy, width, height, boxstyle="round,pad=0.1", fc=color, ec="black", lw=2)
    ax.add_patch(box)
    ax.text(xy[0]+width/2, xy[1]+height/2, text, ha='center', va='center', fontsize=12)

def draw_arrow(ax, start, end):
    ax.annotate('', xy=end, xytext=start, arrowprops=dict(facecolor='black', arrowstyle='->', lw=2))

fig, ax = plt.subplots(figsize=(10, 6))
ax.set_xlim(0, 10)
ax.set_ylim(0, 8)
ax.axis('off')

# Draw components
draw_box(ax, (1, 6), "Token Embedding\n(nn.Embedding)", width=2, height=1)
draw_box(ax, (1, 3.5), "Input Tokens\n(caption so far)", width=2, height=1)
draw_box(ax, (4, 6), "Image Embedding\n(CLIP)", width=2, height=1)
draw_box(ax, (4, 3.5), "Decoder Layer x N\n(Transformer Blocks)", width=2.5, height=1.5, color='lightgreen')
draw_box(ax, (7.2, 5), "Output Projection\n(nn.Linear)", width=2, height=1)
draw_box(ax, (7.2, 2.5), "Vocabulary Logits", width=2, height=1, color='salmon')

# Draw arrows
draw_arrow(ax, (2, 6), (4, 4.25))  # Token Embedding to Decoder
draw_arrow(ax, (2, 4), (4, 4.25))  # Input Tokens to Decoder
draw_arrow(ax, (5, 6), (5.25, 5))  # Image Embedding to Decoder
draw_arrow(ax, (6.5, 4.25), (7.2, 5.5))  # Decoder to Output Projection
draw_arrow(ax, (8.2, 5.5), (8.2, 3))  # Output Projection to Vocabulary Logits

plt.title("Caption Decoder Architecture (Schematic)", fontsize=16)
plt.tight_layout()
plt.show()