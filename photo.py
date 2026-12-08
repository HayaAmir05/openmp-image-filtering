from PIL import Image, ImageDraw, ImageFont
from pathlib import Path
root = Path('project/samples')
board = Image.new('RGB',(960,365),'#edf3f4')
draw = ImageDraw.Draw(board)
font = ImageFont.truetype('DejaVuSans.ttf',19)
draw.text((12,10),'Same portrait detail, four views',font=font,fill='#183441')
for i,(label,suffix) in enumerate([('Original','.jpg'),('Blur','_blur.png'),('Sharpen','_sharpen.png'),('Edge detection','_edges.png')]):
    image = Image.open(root/('grace_hopper'+suffix)).convert('L')
    x,y = image.width//2,image.height//3
    crop = image.crop((x-64,y-64,x+64,y+64)).resize((224,224),Image.Resampling.NEAREST)
    left = 8+i*240
    board.paste(crop,(left,58))
    draw.text((left,298),label,font=font,fill='#183441')
board.save('Photo_Demo.png')
