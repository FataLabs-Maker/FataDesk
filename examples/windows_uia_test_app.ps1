# Small test app for the FataDesk Windows UI Automation adapter.
# Used by the GitHub Actions windows-latest workflow: observe elements,
# type into the Judul field, click Simpan, then check the state file.
# The password field value is never written to the state file.
param(
    [Parameter(Mandatory = $true)]
    [string]$StatePath
)

Add-Type -AssemblyName System.Windows.Forms
Add-Type -AssemblyName System.Drawing

$script:simpan = 0
$script:hapus = 0

$form = New-Object System.Windows.Forms.Form
$form.Text = "FataDesk UIA Test"
$form.Size = New-Object System.Drawing.Size(420, 300)
$form.StartPosition = "CenterScreen"
$form.TopMost = $true

$judul = New-Object System.Windows.Forms.TextBox
$judul.AccessibleName = "Judul"
$judul.Location = New-Object System.Drawing.Point(30, 40)
$judul.Size = New-Object System.Drawing.Size(340, 30)
$form.Controls.Add($judul)

$sandi = New-Object System.Windows.Forms.TextBox
$sandi.AccessibleName = "Kata Sandi"
$sandi.UseSystemPasswordChar = $true
$sandi.Text = "rahasia-uji-jangan-terbaca"
$sandi.Location = New-Object System.Drawing.Point(30, 90)
$sandi.Size = New-Object System.Drawing.Size(340, 30)
$form.Controls.Add($sandi)

$simpanBtn = New-Object System.Windows.Forms.Button
$simpanBtn.Text = "Simpan"
$simpanBtn.Location = New-Object System.Drawing.Point(30, 150)
$simpanBtn.Size = New-Object System.Drawing.Size(150, 40)
$simpanBtn.Add_Click({
    $script:simpan += 1
    $state = "simpan=$script:simpan`nhapus=$script:hapus`njudul=$($judul.Text)`n"
    Set-Content -Path $StatePath -Value $state -Encoding UTF8
})
$form.Controls.Add($simpanBtn)

$hapusBtn = New-Object System.Windows.Forms.Button
$hapusBtn.Text = "Hapus"
$hapusBtn.Location = New-Object System.Drawing.Point(220, 150)
$hapusBtn.Size = New-Object System.Drawing.Size(150, 40)
$hapusBtn.Add_Click({
    $script:hapus += 1
    $state = "simpan=$script:simpan`nhapus=$script:hapus`njudul=$($judul.Text)`n"
    Set-Content -Path $StatePath -Value $state -Encoding UTF8
})
$form.Controls.Add($hapusBtn)

$form.Add_Shown({ $form.Activate() })
[void]$form.ShowDialog()
