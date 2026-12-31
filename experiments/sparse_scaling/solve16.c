/* FP16 triangular solves with L (unit) and U, one inner product per row.
 * Inner products are accumulated in FP32 and rounded to FP16 at the end; no check for a zero pivot.
 * a is row-major. */
typedef _Float16 h;
static h dot(const h*x,const h*y,int n){float s=0;for(int i=0;i<n;i++)s+=(float)x[i]*(float)y[i];return (h)s;}
void solve16(int n,const h*a,h*b){
  for(int i=1;i<n;i++)b[i]=b[i]-dot(a+(long)i*n,b,i);
  for(int i=n-1;i>=0;i--){
    if(i<n-1)b[i]=b[i]-dot(a+(long)i*n+i+1,b+i+1,n-1-i);
    b[i]=b[i]/a[(long)i*n+i];}
}
